"""B4 search at evaluation time (docs/spec/03-belief.md 6절, D-23·D-49, Spec 7 #62).

- ``FullValueNet`` V_full(s, i): every hand + public information from seat i's view -> i's normalized final
  score (R / c, the environment reward). Input = my hand 60 + opponent hands 4 x 60 (slot-major, like the
  Oracle input) + public 381 = 681. Trained by ``FullValueTrainer`` on the B3 policy's self-play.
- ``SearchAgent``: at each decision with two or more legal actions it draws K opponent-hand samples
  (VAE, B2 classifier probabilities through the same Gumbel top-k sampler, or uniform PIMC, D-49), takes the
  B3 policy's top M actions plus pass when legal, plays each candidate in each sample, lets every seat play
  the inner policy until my turn has come back D times or the round ends, and scores the stop state with
  V_full (or the actual normalized settlement). It picks the candidate with the highest mean (ties: higher
  policy score). With tau > 0 it skips the search when the samples agree (mean owner entropy < tau).
- ``B4SearchEvaluator``: evaluation-only run (total_rounds = 0) of one sampler setting.
"""
from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from lexio_rl.belief import oracle_features, unseen_tiles
from lexio_rl.environment import Action, ActionKind, LexioEnv, Observation, PublicHistory
from lexio_rl.experiments.interfaces import AgentFactory, TrainingContext
from .b2 import ClassifierInput
from .b3 import gumbel_top_k_owners, sampler_constraints
from .belief_input import B3, NONE, B3Encoder, belief_level
from .network import PUBLIC_DIM, TILE_COUNT, LexioActionScorer, encode_action, encode_observation
from .ppo import PPOAgent, PPOArgmaxAgent, _build_model, _load_snapshot, _result_dir, _saved_encoder, legal_logits_and_values

FULL_INPUT_DIM = TILE_COUNT + 4 * TILE_COUNT + PUBLIC_DIM            # 681
VALUE_FILE = "value.pt"
VALUE_RESULT = "value_fit.csv"
SEARCH_RESULT = "search.csv"
VALUE_OPTIONS = ("value_learning_rate", "value_batch_size", "value_epochs", "value_holdout")
SEARCH_OPTIONS = ("sampler", "search_samples", "search_candidates", "search_depth", "search_tau")
SAMPLER_NAMES = {"vae": "B4", "b2": "B4-B2", "pimc": "B4-PIMC"}


def full_value_input(observation: Observation, true_hands: Sequence[Sequence[int]]) -> Tensor:
    _, public = encode_observation(observation)
    return torch.cat((torch.from_numpy(observation.hand.astype(np.float32)),
                      torch.from_numpy(oracle_features(observation, true_hands)), public))


class FullValueNet(nn.Module):
    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FULL_INPUT_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.net(inputs).squeeze(-1)


def _ppo_checkpoints(context: TrainingContext) -> dict[str, tuple[Path, dict]]:
    """Dependency PPO checkpoints by belief level ('none' = B0, 'b3' = B3)."""
    found: dict[str, tuple[Path, dict]] = {}
    for directory in context.dependency_checkpoints.values():
        if (directory / "ppo.pt").is_file():
            snapshot = _load_snapshot(directory)
            level = belief_level(snapshot["options"])
            if level in found:
                raise ValueError(f"Two {level} PPO checkpoints in depends_on")
            found[level] = (directory, snapshot)
    return found


def _load_policy(snapshot: dict, device: torch.device) -> LexioActionScorer:
    model = _build_model(snapshot["options"])
    model.load_state_dict(snapshot["model"])
    return model.to(device).eval().requires_grad_(False)


def check_value_options(options: Mapping[str, Any]) -> None:
    unknown = sorted(set(options) - set(VALUE_OPTIONS))
    missing = [key for key in VALUE_OPTIONS if key not in options]
    if unknown or missing:
        raise ValueError(f"full_value options: unknown {unknown}, missing {missing}")
    if (float(options["value_learning_rate"]) <= 0 or int(options["value_batch_size"]) <= 0
            or int(options["value_epochs"]) <= 0 or not 0 < float(options["value_holdout"]) < 1):
        raise ValueError("Invalid full_value options")


class FullValueTrainer:
    """Collects B3-policy self-play in one chunk and fits V_full; the run's agent is that B3 policy."""

    algorithm = "full_value"

    def __init__(self, context: TrainingContext) -> None:
        check_value_options(context.options)
        self.context = context
        self.device = torch.device(context.device)
        policies = _ppo_checkpoints(context)
        if set(policies) != {B3} or len(context.dependency_checkpoints) != 1:
            raise ValueError("full_value needs exactly one B3 PPO run in depends_on (03 6절)")
        (self.source, (_, snapshot)), = zip(context.dependency_checkpoints, policies.values())
        self.policy = _load_policy(snapshot, self.device)
        self.encoder = _saved_encoder(snapshot, self.device)
        self.rng = Random(f"lexio-rl/full-value/{context.seed}")
        self.net = FullValueNet().to(self.device)
        self.rounds_trained = 0
        self.metrics: dict[str, float] = {}

    def _collect(self, rounds: int) -> tuple[Tensor, Tensor, Tensor]:
        agent = PPOAgent(self.policy, self.encoder)       # the policy's own sampling, as in its training
        inputs, targets, round_ids = [], [], []
        for index in range(rounds):
            env = LexioEnv()
            observation = env.reset(self.context.num_players, seed=self.rng.getrandbits(64))
            seats: list[int] = []
            while True:
                inputs.append(full_value_input(observation, env.true_hands()))
                seats.append(observation.seat)
                action = agent.select_action(observation, env.legal_actions(), self.rng,
                                             public_history=env.public_history())
                result = env.step(action)
                if result.done:
                    break
                observation = result.observation
            targets.extend(result.rewards[seat] for seat in seats)
            round_ids.extend([index] * len(seats))
        return torch.stack(inputs), torch.tensor(targets, dtype=torch.float32), torch.tensor(round_ids)

    def train(self, num_rounds: int) -> Mapping[str, float]:
        if self.rounds_trained:
            raise ValueError("full_value collects and fits in one chunk; set eval_interval = total_rounds")
        if not num_rounds:
            return {}
        options = self.context.options
        inputs, targets, round_ids = self._collect(num_rounds)
        holdout = round_ids >= int(num_rounds * (1 - float(options["value_holdout"])))   # last rounds
        train_x, train_y = inputs[~holdout].to(self.device), targets[~holdout].to(self.device)
        val_x, val_y = inputs[holdout].to(self.device), targets[holdout].to(self.device)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=float(options["value_learning_rate"]))
        batch = int(options["value_batch_size"])
        order_rng = torch.Generator().manual_seed(self.rng.getrandbits(63))
        rows, best = [], (math.inf, None)
        for epoch in range(1, int(options["value_epochs"]) + 1):
            self.net.train()
            order = torch.randperm(len(train_x), generator=order_rng).to(self.device)
            for start in range(0, len(order), batch):
                index = order[start:start + batch]
                loss = ((self.net(train_x[index]) - train_y[index]) ** 2).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            train_mse, val_mse = self._mse(train_x, train_y), self._mse(val_x, val_y)
            rows.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse,
                         "val_r2": 1 - val_mse / float(val_y.var(unbiased=False))})
            if val_mse < best[0]:
                best = (val_mse, {k: v.detach().clone() for k, v in self.net.state_dict().items()})
        self.net.load_state_dict(best[1])                   # the epoch with the lowest held-out error
        self.rounds_trained = num_rounds
        chosen = min(rows, key=lambda row: row["val_mse"])
        self.metrics = {"value_val_mse": chosen["val_mse"], "value_val_r2": chosen["val_r2"],
                        "value_epoch": float(chosen["epoch"]), "value_samples": float(len(inputs))}
        result_dir = _result_dir(self.context)
        if result_dir is not None:
            result_dir.mkdir(parents=True, exist_ok=True)
            with (result_dir / VALUE_RESULT).open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        return dict(self.metrics)

    @torch.no_grad()
    def _mse(self, x: Tensor, y: Tensor) -> float:
        self.net.eval()
        return float(torch.cat([(self.net(x[i:i + 8192]) - y[i:i + 8192]) ** 2
                                for i in range(0, len(x), 8192)]).mean())

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({"algorithm": self.algorithm, "net": self.net.state_dict(), "source": self.source,
                    "rounds_trained": self.rounds_trained, "metrics": self.metrics}, directory / VALUE_FILE)

    def load(self, directory: Path) -> None:
        saved = torch.load(directory / VALUE_FILE, map_location="cpu", weights_only=True)
        if saved["source"] != self.source:
            raise ValueError(f"V_full was trained from {saved['source']}, not {self.source}")
        self.net.load_state_dict(saved["net"])
        self.rounds_trained, self.metrics = int(saved["rounds_trained"]), dict(saved["metrics"])

    def agent_factory(self) -> AgentFactory:
        return lambda: PPOArgmaxAgent(self.policy, self.encoder)

    @staticmethod
    def final_result_files(options: Mapping[str, Any]) -> tuple[str, ...]:
        return (VALUE_RESULT,)


def load_full_value(directory: Path, device: torch.device) -> FullValueNet:
    saved = torch.load(directory / VALUE_FILE, map_location="cpu", weights_only=True)
    net = FullValueNet()
    net.load_state_dict(saved["net"])
    return net.to(device).eval().requires_grad_(False)


def owner_entropy(owners: np.ndarray, unseen: np.ndarray) -> float:
    """Mean over U of the entropy (nats) of the sampled owner distribution (03 6절 확신 판단)."""
    entropies = []
    for tile in np.flatnonzero(unseen):
        _, counts = np.unique(owners[:, tile], return_counts=True)
        p = counts / counts.sum()
        entropies.append(float(-(p * np.log(p)).sum()))
    return float(np.mean(entropies)) if entropies else 0.0


class SearchStats:
    def __init__(self) -> None:
        self.decisions = 0          # evaluated decisions with two or more legal actions
        self.searches = 0
        self.leaves = 0
        self.terminal_leaves = 0


class SearchAgent:
    """B4 at evaluation time; reads my observation and the public history only (D-04)."""

    wants_public_history = True

    def __init__(self, policy: LexioActionScorer, encoder: B3Encoder, inner: LexioActionScorer,
                 value: FullValueNet, sampler: str, samples: int, candidates: int, depth: int, tau: float,
                 stats: SearchStats | None = None) -> None:
        if sampler not in SAMPLER_NAMES:
            raise ValueError(f"sampler must be one of {', '.join(SAMPLER_NAMES)}")
        self.policy, self.encoder, self.inner, self.value = policy, encoder, inner, value
        self.sampler, self.samples, self.candidates, self.depth, self.tau = sampler, samples, candidates, depth, tau
        self.stats = stats or SearchStats()
        self.name = SAMPLER_NAMES[sampler] + (f"-tau{tau:g}" if tau > 0 else "")
        self.device = next(policy.parameters()).device

    def worlds(self, sample: ClassifierInput, observation: Observation, history: PublicHistory,
               generator: torch.Generator) -> np.ndarray:
        """(K, 60) sampled opponent slots per tile from this agent's sampler."""
        if self.sampler == "vae":
            return self.encoder.vae.sample_owners(sample, observation, history, generator, self.samples)
        if self.sampler == "b2":
            log_p = torch.log(self.encoder.module.probabilities(sample)[0].double().clamp(min=1e-12))
        else:
            log_p = torch.zeros((TILE_COUNT, 4), dtype=torch.float64)
        counts, fixed = sampler_constraints(observation, history)
        return gumbel_top_k_owners(log_p.expand(self.samples, -1, -1), sample.unseen.numpy(), counts, fixed,
                                   generator)

    def select_action(self, observation: Observation, legal_actions: Sequence[Action], rng: Random, *,
                      public_history: PublicHistory | None = None) -> Action:
        if public_history is None:
            raise ValueError("B4 needs the round's public history")
        if len(legal_actions) == 1:
            return legal_actions[0]
        generator = torch.Generator().manual_seed(rng.getrandbits(63))
        state, sample, _ = self.encoder.encode_owners(observation, public_history, generator)
        with torch.inference_mode():
            scores = self.policy.score_actions(state, [encode_action(a) for a in legal_actions]).cpu()
        owners = self.worlds(sample, observation, public_history, generator)
        self.stats.decisions += 1
        if self.tau > 0 and owner_entropy(owners, unseen_tiles(observation).astype(bool)) < self.tau:
            return legal_actions[int(scores.argmax())]
        self.stats.searches += 1
        chosen = scores.argsort(descending=True).tolist()[: self.candidates]
        passes = [i for i, action in enumerate(legal_actions) if action.kind == ActionKind.PASS]
        chosen += [i for i in passes if i not in chosen]
        values = self.imagine(observation, public_history, owners, [legal_actions[i] for i in chosen])
        best = max(range(len(chosen)), key=lambda c: (values[c], float(scores[chosen[c]])))
        return legal_actions[chosen[best]]

    @torch.inference_mode()
    def imagine(self, observation: Observation, history: PublicHistory, owners: np.ndarray,
                candidates: Sequence[Action]) -> list[float]:
        """Mean stop-state value of each candidate over the samples (03 6절 절차 4·5)."""
        seat, players = observation.seat, history.num_players
        mine = [int(t) for t in np.flatnonzero(observation.hand)]
        totals = [0.0] * len(candidates)
        games: list[list[Any]] = []          # [env, candidate index, my returned turns]
        leaves: list[tuple[Tensor, int]] = []
        for assignment in owners:
            hands = [mine if other == seat else
                     [int(t) for t in np.flatnonzero(assignment == (other - seat - 1) % players)]
                     for other in range(players)]
            base = LexioEnv.from_sample(history, hands)
            for index, action in enumerate(candidates):
                env = base.clone()
                result = env.step(action)
                if result.done:
                    totals[index] += result.rewards[seat]
                    self.stats.terminal_leaves += 1
                else:
                    games.append([env, index, 0])
        while games:
            moving = []
            for game in games:
                env = game[0]
                if env.current_player == seat:
                    game[2] += 1
                    if game[2] >= self.depth:            # my turn has come back D times: score with V_full
                        leaves.append((full_value_input(env.observe(), env.true_hands()), game[1]))
                        continue
                moving.append(game)
            if not moving:
                break
            observations = [game[0].observe() for game in moving]
            legal_sets = [game[0].legal_actions() for game in moving]
            logits, _, _ = legal_logits_and_values(
                self.inner, [encode_observation(o) for o in observations],
                [[encode_action(a) for a in legal] for legal in legal_sets])
            picks = logits.argmax(dim=1).tolist()
            games = []
            for game, legal, pick in zip(moving, legal_sets, picks):
                result = game[0].step(legal[pick])
                if result.done:
                    totals[game[1]] += result.rewards[seat]
                    self.stats.terminal_leaves += 1
                else:
                    games.append(game)
        if leaves:
            values = self.value(torch.stack([x for x, _ in leaves]).to(self.device)).cpu().tolist()
            for (_, index), value in zip(leaves, values):
                totals[index] += value
            self.stats.leaves += len(leaves)
        return [total / len(owners) for total in totals]


def check_search_options(options: Mapping[str, Any]) -> None:
    unknown = sorted(set(options) - set(SEARCH_OPTIONS))
    missing = [key for key in SEARCH_OPTIONS if key not in options]
    if unknown or missing:
        raise ValueError(f"b4_search options: unknown {unknown}, missing {missing}")
    if options["sampler"] not in SAMPLER_NAMES:
        raise ValueError(f"sampler must be one of {', '.join(SAMPLER_NAMES)}")
    if min(int(options[k]) for k in ("search_samples", "search_candidates", "search_depth")) <= 0 \
            or float(options["search_tau"]) < 0:
        raise ValueError("Invalid b4_search options")


class SearchHook:
    """Writes search.csv (search rate and leaf counts) after the final evaluation."""

    result_files = (SEARCH_RESULT,)

    def __init__(self, stats: SearchStats) -> None:
        self.stats = stats

    def observe(self, record: Any) -> None:
        pass

    def write(self, directory: Path) -> None:
        s = self.stats
        with (directory / SEARCH_RESULT).open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["decisions", "searches", "search_rate", "value_leaves", "terminal_leaves"])
            writer.writerow([s.decisions, s.searches, s.searches / s.decisions if s.decisions else 0.0,
                             s.leaves, s.terminal_leaves])


class B4SearchEvaluator:
    """Evaluation-only run of one B4 sampler setting; depends_on = B3 run, B0 run, full_value run."""

    STATE_FILE = "b4_search.json"

    def __init__(self, context: TrainingContext) -> None:
        check_search_options(context.options)
        self.context = context
        device = torch.device(context.device)
        policies = _ppo_checkpoints(context)
        values = [d for d in context.dependency_checkpoints.values() if (d / VALUE_FILE).is_file()]
        if set(policies) != {B3, NONE} or len(values) != 1 or len(context.dependency_checkpoints) != 3:
            raise ValueError("b4_search needs depends_on = the B3 PPO run, the B0 PPO run and the full_value run")
        b3_snapshot, b0_snapshot = policies[B3][1], policies[NONE][1]
        self.policy = _load_policy(b3_snapshot, device)
        self.encoder = _saved_encoder(b3_snapshot, device)
        self.inner = _load_policy(b0_snapshot, device)
        self.value = load_full_value(values[0], device)
        self.sources = sorted(context.dependency_checkpoints)
        self.stats = SearchStats()

    def train(self, num_rounds: int) -> Mapping[str, float]:
        if num_rounds:
            raise ValueError("b4_search only evaluates; set total_rounds = 0")
        return {}

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / self.STATE_FILE).write_text(json.dumps({"sources": self.sources}), encoding="utf-8")

    def load(self, directory: Path) -> None:
        saved = json.loads((directory / self.STATE_FILE).read_text(encoding="utf-8"))["sources"]
        if saved != self.sources:
            raise ValueError(f"Checkpoint was evaluated from {saved}, not {self.sources}")

    def agent_factory(self) -> AgentFactory:
        o = self.context.options
        return lambda: SearchAgent(self.policy, self.encoder, self.inner, self.value, str(o["sampler"]),
                                   int(o["search_samples"]), int(o["search_candidates"]), int(o["search_depth"]),
                                   float(o["search_tau"]), self.stats)

    def final_evaluation_hook(self) -> SearchHook:
        return SearchHook(self.stats)

    @staticmethod
    def final_result_files(options: Mapping[str, Any]) -> tuple[str, ...]:
        return (SEARCH_RESULT,)
