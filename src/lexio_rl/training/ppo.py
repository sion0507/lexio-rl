"""PPO self-play trainer for Spec 4-2 (#28, docs/spec/04-training.md section 3, D-82~D-85).

The policy is a softmax over the shared scorer's legal-action scores and the value
is the scorer's linear head on the same state embedding (D-80, network.py). One
network plays every seat. GAE links each seat's own consecutive decisions only
(gamma = 1, V = 0 after the seat's last decision, reward R/c on that decision).

Belief levels (Spec 5-7 #47, D-109) reuse the Q methods' input path: each decision
stores the input its seat saw at sampling time, so log pi_old and the update input
match even while the B2 classifier changes; the classifier takes one step per PPO
optimizer step.

Pure helpers (``legal_logits_and_values``, ``gae_by_seat``, ``ppo_loss``,
``sample_index``) are kept separate from the trainer so that the formulas can be
checked on short hand-made trajectories.
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random

import torch
from torch import Tensor, nn

from lexio_rl.environment import Action, LexioEnv, Observation, PublicHistory
from lexio_rl.experiments.interfaces import AgentFactory, TrainingContext
from lexio_rl.stage2_names import BELIEF_OPTION, ORACLE_REFERENCE_OPTION, SELFPLAY_DEALS_OPTION
from .b2 import REQUIRED_OPTIONS as B2_OPTIONS, WARMUP_OPTION, B2Module
from .b3 import ANNEAL_OPTION, REQUIRED_OPTIONS as B3_OPTIONS, B3Module
from .belief_input import (
    B2, B3, NO_BELIEF, B2Encoder, B3Encoder, StateEncoder, belief_level, comparable_options, configure_agent,
)
from .network import LexioActionScorer, encode_action
from .rng_state import restore_torch_rng, torch_rng_snapshot
from .stage2 import BeliefTrainer, selfplay_deals

CHECKPOINT_FILE = "ppo.pt"
CHECKPOINT_VERSION = 1
ADVANTAGE_EPS = 1e-8
STATS_FILE = "ppo_stats.csv"
STATS_METRICS = (
    "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "explained_variance",
)
STATS_COLUMNS = ("rounds", "update", "decisions", *STATS_METRICS)
OPTION_KEYS = frozenset({
    "model_dim", "attention_heads", "learning_rate", "rounds_per_update", "epochs",
    "minibatch_size", "clip_epsilon", "gae_lambda", "value_coef", "entropy_coef",
    "max_grad_norm",
})
# Stage 2 only (D-99~D-102); stage-1 configs have none of them.
BELIEF_KEYS = frozenset({
    BELIEF_OPTION, ORACLE_REFERENCE_OPTION, SELFPLAY_DEALS_OPTION, *B2_OPTIONS, WARMUP_OPTION, *B3_OPTIONS, ANNEAL_OPTION,
})

EncodedState = tuple[Tensor, Tensor]


def check_options(options: Mapping) -> None:
    """Reject missing, unknown or out-of-range PPO ``[trainer_options]`` (D-75).

    The trainer calls this on construction, and the Spec 3 run-list check calls
    it for every PPO config so that ``list``/``status`` report a typo before any
    run starts (registry ``TRAINER_OPTION_CHECKS``).
    """
    missing = sorted(OPTION_KEYS.difference(options))
    if missing:
        raise ValueError("PPO requires explicit [trainer_options] values: " + ", ".join(missing))
    unknown = sorted(set(options).difference(OPTION_KEYS | BELIEF_KEYS))
    if unknown:
        raise ValueError("Unknown PPO [trainer_options] keys: " + ", ".join(unknown))
    integers = {key: int(options[key]) for key in
                ("model_dim", "attention_heads", "rounds_per_update", "epochs", "minibatch_size")}
    reals = {key: float(options[key]) for key in
             ("learning_rate", "clip_epsilon", "gae_lambda", "value_coef", "entropy_coef",
              "max_grad_norm")}
    if (min(integers.values()) <= 0
            or not 0 < reals["clip_epsilon"] < 1 or not 0 <= reals["gae_lambda"] <= 1
            or reals["value_coef"] < 0 or reals["entropy_coef"] < 0
            or reals["max_grad_norm"] <= 0 or reals["learning_rate"] <= 0):
        raise ValueError("Invalid PPO training options")
    level = belief_level(options)
    selfplay_deals(options, level)
    missing_b2 = [key for key in B2_OPTIONS if key not in options] if level in (B2, B3) else []
    if missing_b2:
        raise ValueError("B2/B3 require explicit [trainer_options] values: " + ", ".join(missing_b2))
    missing_b3 = [key for key in B3_OPTIONS if key not in options] if level == B3 else []
    if missing_b3:
        raise ValueError("B3 requires explicit [trainer_options] values: " + ", ".join(missing_b3))
    if level != B3 and any(key in options for key in (*B3_OPTIONS, ANNEAL_OPTION)):
        raise ValueError("vae_* options are only for belief level b3")


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def legal_logits_and_values(
    model: LexioActionScorer,
    states: Sequence[EncodedState],
    legal_sets: Sequence[Sequence[Tensor]],
) -> tuple[Tensor, Tensor, Tensor]:
    """Score every legal action of every state, embedding each state once.

    Returns ``(logits [B, K], mask [B, K], values [B])`` where ``K`` is the
    largest number of legal actions in the batch. Padding positions hold
    ``-inf`` so they receive zero probability; ``mask`` is True for real
    candidates. The score is the same state-action dot product as
    ``LexioActionScorer.score_actions`` and the value is its PPO head.
    """
    if len(states) != len(legal_sets):
        raise ValueError("Expected one legal action list per state")
    if not states:
        raise ValueError("Empty state batch")
    counts = [len(actions) for actions in legal_sets]
    if min(counts) == 0:
        raise ValueError("Every state needs at least one legal action")
    embeddings = model.state_embedding(states)
    device = embeddings.device
    actions = model.action_mlp(torch.stack(
        [action for legal in legal_sets for action in legal]
    ).to(device=device, dtype=torch.float32))
    rows = torch.repeat_interleave(
        torch.arange(len(states), device=device), torch.tensor(counts, device=device)
    )
    columns = torch.cat([torch.arange(count, device=device) for count in counts])
    scores = (actions * embeddings[rows]).sum(dim=-1)
    width = max(counts)
    logits = torch.full((len(states), width), float("-inf"), device=device, dtype=scores.dtype)
    logits = logits.index_put((rows, columns), scores)
    mask = torch.zeros((len(states), width), dtype=torch.bool, device=device)
    mask[rows, columns] = True
    values = model.value_head(embeddings).squeeze(-1)
    return logits, mask, values


def gae_by_seat(
    seats: Sequence[int],
    last: Sequence[bool],
    rewards: Sequence[float],
    values: Sequence[float] | Tensor,
    lam: float,
) -> tuple[Tensor, Tensor]:
    """GAE over each seat's own decisions in chronological order (gamma = 1).

    ``last[i]`` marks a seat's final decision of its round; the value after it
    is 0 and nothing is bootstrapped across rounds. Other seats' decisions in
    between are skipped, so the "next state" of a decision is the same seat's
    next decision (D-20). Returns ``(advantages, returns)`` with
    ``returns = advantages + values`` (docs/spec/04-training.md section 3).
    """
    if not 0 <= lam <= 1:
        raise ValueError("gae_lambda must be in [0, 1]")
    values = [float(v) for v in (values.tolist() if isinstance(values, Tensor) else values)]
    size = len(seats)
    if not (len(last) == len(rewards) == len(values) == size):
        raise ValueError("seats, last, rewards and values must have the same length")
    advantages = [0.0] * size
    following: dict[int, tuple[float, float]] = {}   # seat -> (value, advantage) of its next decision
    for index in range(size - 1, -1, -1):
        seat = seats[index]
        if last[index]:
            next_value, next_advantage = 0.0, 0.0
        elif seat in following:
            next_value, next_advantage = following[seat]
        else:
            raise ValueError(
                f"Decision {index} of seat {seat} is not marked last but has no later decision"
            )
        delta = float(rewards[index]) + next_value - values[index]
        advantages[index] = delta + lam * next_advantage
        following[seat] = (values[index], advantages[index])
    adv = torch.tensor(advantages, dtype=torch.float32)
    return adv, adv + torch.tensor(values, dtype=torch.float32)


def ppo_loss(
    logits: Tensor,
    mask: Tensor,
    chosen: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    returns: Tensor,
    values: Tensor,
    *,
    clip_epsilon: float,
    value_coef: float,
    entropy_coef: float,
) -> tuple[Tensor, dict[str, float]]:
    """Clipped PPO objective + value MSE - entropy bonus over legal actions only.

    Advantages are normalized inside this minibatch (mean 0, std 1, denominator
    std + 1e-8); a minibatch of one decision is left unnormalized.
    """
    log_probs_all = torch.log_softmax(logits, dim=-1)
    log_probs = log_probs_all.gather(1, chosen.view(-1, 1)).squeeze(1)
    probs = log_probs_all.exp()
    # Padding has p = 0 and log p = -inf; fill before multiplying so no NaN reaches backward.
    entropy = -(probs * log_probs_all.masked_fill(~mask, 0.0)).sum(dim=-1)

    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + ADVANTAGE_EPS)
    log_ratio = log_probs - old_log_probs
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon)
    policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
    value_loss = (values - returns).pow(2).mean()
    entropy_mean = entropy.mean()
    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_mean
    with torch.no_grad():
        stats = {
            "policy_loss": float(policy_loss),
            "value_loss": float(value_loss),
            "entropy": float(entropy_mean),
            "approx_kl": float(((ratio - 1) - log_ratio).mean()),
            "clip_fraction": float(((ratio - 1).abs() > clip_epsilon).float().mean()),
        }
    return loss, stats


def _cpu_float64(scores: Tensor) -> Tensor:
    """Copy to the CPU first, then widen: MPS (Apple Silicon) has no float64."""
    return scores.detach().cpu().to(torch.float64)


def chosen_log_prob(scores: Tensor, chosen: int) -> float:
    """log softmax(scores)[chosen] in float64 on the CPU, whatever device scored it."""
    return float(torch.log_softmax(_cpu_float64(scores), -1)[chosen])


def sample_index(logits: Tensor | Sequence[float], rng: Random) -> int:
    """Sample from softmax(logits) with one ``rng.random()`` draw (no torch RNG).

    Probabilities are computed in float64 and the first index whose cumulative
    probability exceeds the draw is returned, so the result depends only on
    the logits and the supplied ``random.Random`` state.
    """
    values = _cpu_float64(logits).reshape(-1).tolist() \
        if isinstance(logits, Tensor) else [float(x) for x in logits]
    if not values:
        raise ValueError("No candidates to sample from")
    if not all(math.isfinite(x) for x in values):
        raise FloatingPointError("PPO action scores are not finite")
    top = max(values)
    weights = [math.exp(x - top) for x in values]
    threshold = rng.random() * math.fsum(weights)
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if threshold < cumulative:
            return index
    return len(weights) - 1


# ---------------------------------------------------------------------------
# Agents (evaluation)
# ---------------------------------------------------------------------------

class _PPOEvaluationAgent:
    """Scores legal actions on the level's input; belief levels declare the harness inputs (D-97)."""

    name = "PPO"

    def __init__(self, model: LexioActionScorer, encoder: StateEncoder = NO_BELIEF) -> None:
        self.model = model
        configure_agent(self, encoder)

    def _scores(self, observation: Observation, legal_actions: Sequence[Action],
                public_history: PublicHistory | None, true_hands, rng: Random) -> Tensor:
        if not legal_actions:
            raise ValueError("No legal actions")
        self.model.eval()
        with torch.inference_mode():
            scores = self.model.score_actions(self.encoder.encode(observation, public_history, true_hands, rng),
                                              [encode_action(a) for a in legal_actions])
        if not torch.isfinite(scores).all():
            raise FloatingPointError("PPO action scores are not finite")
        return scores


class PPOAgent(_PPOEvaluationAgent):
    """Secondary evaluation policy (D-89): samples using the harness-supplied RNG only."""

    name = "PPO"

    def select_action(self, observation: Observation, legal_actions: Sequence[Action], rng: Random,
                      *, public_history: PublicHistory | None = None, true_hands=None) -> Action:
        scores = self._scores(observation, legal_actions, public_history, true_hands, rng)
        return legal_actions[sample_index(scores, rng)]


class PPOArgmaxAgent(_PPOEvaluationAgent):
    """Main evaluation policy (D-89): the most probable legal action, rng unused."""

    name = "PPO-argmax"

    def select_action(self, observation: Observation, legal_actions: Sequence[Action], rng: Random,
                      *, public_history: PublicHistory | None = None, true_hands=None) -> Action:
        scores = self._scores(observation, legal_actions, public_history, true_hands, rng)
        return legal_actions[int(scores.argmax())]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Decision:
    """One self-play decision kept until the next PPO update (spec 04:101)."""

    seat: int
    state: EncodedState
    legal: tuple[Tensor, ...]
    chosen: int
    old_log_prob: float          # log pi_old(chosen) at sampling time (spec 04:101)
    reward: float = 0.0
    last: bool = False

    def to_saved(self) -> dict:
        return {"seat": self.seat, "hand": self.state[0], "public": self.state[1],
                "legal": self.legal, "chosen": self.chosen, "old_log_prob": self.old_log_prob,
                "reward": self.reward, "last": self.last}

    @classmethod
    def from_saved(cls, item: Mapping) -> "Decision":
        return cls(int(item["seat"]), (item["hand"], item["public"]), tuple(item["legal"]),
                   int(item["chosen"]), float(item["old_log_prob"]), float(item["reward"]),
                   bool(item["last"]))


def _build_model(options: Mapping) -> LexioActionScorer:
    return LexioActionScorer(dim=int(options["model_dim"]), heads=int(options["attention_heads"]),
                             belief_dim=StateEncoder(belief_level(options)).dim)


def _load_snapshot(directory: Path) -> dict:
    """Read ``ppo.pt`` and refuse other versions or algorithms (e.g. a SARSA checkpoint)."""
    snapshot = torch.load(Path(directory) / CHECKPOINT_FILE, map_location="cpu", weights_only=True)
    if snapshot.get("version") != CHECKPOINT_VERSION or snapshot.get("algorithm") != PPOTrainer.algorithm:
        raise ValueError(f"Unsupported PPO checkpoint version or algorithm in {directory}")
    return snapshot


def _result_dir(context: TrainingContext) -> Path | None:
    """Where the runner keeps this run's committed results, derived from log_dir.

    The Spec 3 runner passes ``RepoPaths.log_dir`` (``runs/<id>`` or
    ``runs/quick/<id>/logs``); the matching ``RepoPaths.result_dir`` is used so
    the runner itself needs no change. Any other log_dir (unit tests, scripts)
    returns None and the PPO statistics stay in the detailed log only.
    """
    from lexio_rl.experiments.paths import RepoPaths

    log_dir = Path(context.log_dir)
    for depth, quick in ((1, False), (3, True)):
        if len(log_dir.parents) <= depth:
            continue
        paths = RepoPaths(log_dir.parents[depth])
        if paths.log_dir(context.run_id, quick=quick) == log_dir:
            return paths.result_dir(context.run_id, quick=quick)
    return None


class PPOTrainer(BeliefTrainer):
    """Spec 3 Trainer protocol: train / save / load / agent_factory."""

    supports_b3 = True

    algorithm = "ppo"

    def __init__(self, context: TrainingContext) -> None:
        self.context = context
        options = dict(context.options)
        check_options(options)
        if context.total_rounds is None or context.total_rounds < 0:
            raise ValueError("PPO requires the run's total_rounds from the Spec 3 runner")
        self.rounds_per_update = int(options["rounds_per_update"])
        self.epochs = int(options["epochs"])
        self.minibatch_size = int(options["minibatch_size"])
        self.clip_epsilon = float(options["clip_epsilon"])
        self.gae_lambda = float(options["gae_lambda"])
        self.value_coef = float(options["value_coef"])
        self.entropy_coef = float(options["entropy_coef"])
        self.max_grad_norm = float(options["max_grad_norm"])
        learning_rate = float(options["learning_rate"])
        self.total_rounds = int(context.total_rounds)
        self.device = torch.device(context.device)
        self.rng = Random(context.seed)
        torch.manual_seed(context.seed % (1 << 63))
        self.rounds_trained = 0
        self._init_belief()            # B2 classifier first, like the Q methods
        self.model = _build_model(options).to(self.device)
        self._init_oracle_reference()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.updates_done = 0
        self.optimizer_steps = 0
        self.pending: list[Decision] = []
        self.pending_rounds = 0
        result_dir = _result_dir(context)
        self.stats_path = result_dir / STATS_FILE if result_dir is not None else None
        self._stats_synced = False

    # -- self-play ---------------------------------------------------------

    def _play_round(self) -> list[Decision]:
        env = LexioEnv()
        observation = env.reset(self.context.num_players, seed=self.rng.getrandbits(64))
        decisions: list[Decision] = []
        self.model.eval()
        while True:
            legal_actions = env.legal_actions()
            state = self._encode_decision(observation, env)
            legal = tuple(encode_action(action) for action in legal_actions)
            with torch.inference_mode():
                scores = self.model.score_actions(state, list(legal))
            chosen = sample_index(scores, self.rng)
            old_log_prob = chosen_log_prob(scores, chosen)
            decisions.append(Decision(observation.seat, state, legal, chosen, old_log_prob))
            outcome = env.step(legal_actions[chosen])
            if outcome.done:
                break
            observation = outcome.observation
        final_index = {decision.seat: i for i, decision in enumerate(decisions)}
        for seat, index in final_index.items():
            decisions[index] = replace(decisions[index], reward=float(outcome.rewards[seat]),
                                       last=True)
        return decisions

    # -- update ------------------------------------------------------------

    def _forward(self, batch: Sequence[Decision]) -> tuple[Tensor, Tensor, Tensor]:
        return legal_logits_and_values(
            self.model, [d.state for d in batch], [d.legal for d in batch]
        )

    def _update(self) -> dict[str, float]:
        batch = self.pending
        size = len(batch)
        chosen = torch.tensor([d.chosen for d in batch], device=self.device)
        # log pi_old comes from sampling time; V_old is computed once with theta_old
        # (no update happens during the rollout, so theta_old is the current model).
        old_log_probs_t = torch.tensor([d.old_log_prob for d in batch], dtype=torch.float32,
                                       device=self.device)
        self.model.eval()
        with torch.no_grad():
            old_values_t = torch.cat([
                self._forward(batch[start:start + self.minibatch_size])[2]
                for start in range(0, size, self.minibatch_size)
            ])
        if not (torch.isfinite(old_log_probs_t).all() and torch.isfinite(old_values_t).all()):
            raise FloatingPointError("PPO rollout log-probabilities or values are not finite")
        advantages, returns = gae_by_seat(
            [d.seat for d in batch], [d.last for d in batch], [d.reward for d in batch],
            old_values_t.cpu(), self.gae_lambda,
        )
        advantages, returns = advantages.to(self.device), returns.to(self.device)

        self.model.train()
        totals: dict[str, float] = {}
        steps = 0
        b2_losses: list[float] = []
        b3_losses: list[float] = []
        for _ in range(self.epochs):
            order = list(range(size))
            self.rng.shuffle(order)
            for start in range(0, size, self.minibatch_size):
                rows = order[start:start + self.minibatch_size]
                index = torch.tensor(rows, device=self.device)
                logits, mask, values = self._forward([batch[i] for i in rows])
                loss, stats = ppo_loss(
                    logits, mask, chosen[index], old_log_probs_t[index], advantages[index],
                    returns[index], values, clip_epsilon=self.clip_epsilon,
                    value_coef=self.value_coef, entropy_coef=self.entropy_coef,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("PPO loss is not finite")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.optimizer_steps += 1
                steps += 1
                # B2: one classifier step per policy step, own optimizer and RNG (D-102, D-109).
                if self.b2 is not None:
                    b2_losses.append(self.b2.update())
                if self.b3 is not None:   # B3: one VAE step per policy step, same buffer (Spec 6)
                    b3_losses.append(self.b3.update(self.b3.kl_scale(self.rounds_trained, self.context.total_rounds)))
                for key, value in stats.items():
                    totals[key] = totals.get(key, 0.0) + value
        self.updates_done += 1
        variance = float(returns.var(unbiased=False)) if size > 1 else 0.0
        residual = float((returns - old_values_t).var(unbiased=False)) if size > 1 else 0.0
        summary = {key: value / steps for key, value in totals.items()}
        summary["explained_variance"] = 1.0 - residual / variance if variance > 0 else 0.0
        summary["decisions"] = float(size)
        if self.b2 is not None:
            summary["b2_classifier_loss"] = sum(b2_losses) / len(b2_losses)
        if self.b3 is not None:
            summary["b3_vae_loss"] = sum(b3_losses) / len(b3_losses)
            summary["b3_vae_reconstruction"] = self.b3.last_reconstruction
            summary["b3_vae_kl"] = self.b3.last_kl
        self.pending = []
        self.pending_rounds = 0
        self._write_stats(summary)
        return summary

    # -- results-folder statistics (D-85) -------------------------------------

    def _write_stats(self, summary: Mapping[str, float]) -> None:
        if self.stats_path is None:
            return
        if not self._stats_synced:
            # Rows from an interrupted attempt after the resumed point (or from a
            # restart without any checkpoint) are recomputed, so drop them first.
            self._truncate_stats(keep_through=self.updates_done - 1)
            self._stats_synced = True
        self.stats_path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.stats_path.is_file()
        with self.stats_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            if is_new:
                writer.writerow(STATS_COLUMNS)
            writer.writerow([self.rounds_trained, self.updates_done, int(summary["decisions"]),
                             *(repr(float(summary[k])) for k in STATS_METRICS)])

    def _truncate_stats(self, keep_through: int) -> None:
        """Keep only rows of updates 1..keep_through."""
        if self.stats_path is None or not self.stats_path.is_file():
            return
        with self.stats_path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))
        kept = rows[:1] + [row for row in rows[1:] if row and int(row[1]) <= keep_through]
        # Write a temporary file and swap it in, so a crash here never loses the kept rows.
        temporary = self.stats_path.with_name(self.stats_path.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file, lineterminator="\n").writerows(kept)
        temporary.replace(self.stats_path)

    # -- Spec 3 protocol -----------------------------------------------------

    def train(self, num_rounds: int) -> Mapping[str, float]:
        if num_rounds < 0:
            raise ValueError("num_rounds must be nonnegative")
        if self.rounds_trained + num_rounds > self.total_rounds:
            raise ValueError("Training past the run's total_rounds")
        rollout_seconds = update_seconds = 0.0
        updates: list[dict[str, float]] = []
        for _ in range(num_rounds):
            started = time.perf_counter()
            self.pending.extend(self._play_round())
            rollout_seconds += time.perf_counter() - started
            self.pending_rounds += 1
            self.rounds_trained += 1
            # Leftover rounds at the end of the run are trained on, not dropped.
            if self.pending_rounds == self.rounds_per_update or self.rounds_trained == self.total_rounds:
                started = time.perf_counter()
                updates.append(self._update())
                update_seconds += time.perf_counter() - started
        stats = {(key if key.startswith(("b2_", "b3_")) else f"ppo_{key}"): sum(u[key] for u in updates) / len(updates)
                 for key in (updates[0] if updates else ())}
        stats.update(
            ppo_rounds=float(self.rounds_trained), ppo_updates=float(self.updates_done),
            ppo_optimizer_steps=float(self.optimizer_steps),
            ppo_pending_rounds=float(self.pending_rounds),
            ppo_rollout_seconds=rollout_seconds, ppo_update_seconds=update_seconds,
        )
        return stats

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        snapshot = {
            "version": CHECKPOINT_VERSION, "algorithm": self.algorithm,
            "options": dict(self.context.options), "num_players": self.context.num_players,
            "total_rounds": self.total_rounds,
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "rng": self.rng.getstate(), **torch_rng_snapshot(self.device),
            "rounds_trained": self.rounds_trained, "updates_done": self.updates_done,
            "optimizer_steps": self.optimizer_steps, "pending_rounds": self.pending_rounds,
            # Rounds collected since the last update (bit-exact resume across chunks).
            "pending": [d.to_saved() for d in self.pending],
            **self._belief_state(),
        }
        temporary = directory / (CHECKPOINT_FILE + ".tmp")
        torch.save(snapshot, temporary)
        temporary.replace(directory / CHECKPOINT_FILE)

    def load(self, directory: Path) -> None:
        snapshot = _load_snapshot(directory)
        if (comparable_options(snapshot["options"]) != comparable_options(self.context.options)
                or snapshot["num_players"] != self.context.num_players):
            raise ValueError("Checkpoint configuration differs from this run")
        if snapshot["total_rounds"] != self.total_rounds:
            raise ValueError("Checkpoint total_rounds differs from this run")
        self.model.load_state_dict(snapshot["model"])
        self.optimizer.load_state_dict(snapshot["optimizer"])
        self.rng.setstate(snapshot["rng"])
        restore_torch_rng(self.device, snapshot)
        self.rounds_trained = int(snapshot["rounds_trained"])
        self.updates_done = int(snapshot["updates_done"])
        self.optimizer_steps = int(snapshot["optimizer_steps"])
        self.pending_rounds = int(snapshot["pending_rounds"])
        self.pending = [Decision.from_saved(item) for item in snapshot["pending"]]
        self._restore_belief_state(snapshot)
        self._truncate_stats(keep_through=self.updates_done)
        self._stats_synced = True

    def agent_factory(self) -> AgentFactory:
        # Curves and the final evaluation use argmax, like greedy Q methods (D-89).
        return lambda: PPOArgmaxAgent(self.model, self.belief)


class PPOSampleEvaluator:
    """Evaluation-only "trainer" for the secondary sampling result (D-85, D-89).

    The run-list row names the PPO run in ``depends_on``; its final checkpoint
    is loaded and evaluated with the sampling ``PPOAgent``. Use ``total_rounds = 0``.
    """

    STATE_FILE = "ppo_sample.json"

    def __init__(self, context: TrainingContext) -> None:
        if context.options:
            raise ValueError("ppo_sample takes no [trainer_options]")
        if len(context.dependency_checkpoints) != 1:
            raise ValueError("ppo_sample needs exactly one PPO run in depends_on")
        (self.source, directory), = context.dependency_checkpoints.items()
        snapshot = _load_snapshot(directory)
        if snapshot["num_players"] != context.num_players:
            raise ValueError(f"{self.source} was trained for {snapshot['num_players']} players, "
                             f"not {context.num_players}")
        device = torch.device(context.device)
        self.model = _build_model(snapshot["options"])
        self.model.load_state_dict(snapshot["model"])
        self.model.to(device).eval()
        self.encoder = _saved_encoder(snapshot, device)

    def train(self, num_rounds: int) -> Mapping[str, float]:
        if num_rounds:
            raise ValueError("ppo_sample only evaluates; set total_rounds = 0")
        return {}

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / self.STATE_FILE).write_text(json.dumps({"source": self.source}), encoding="utf-8")

    def load(self, directory: Path) -> None:
        saved = json.loads((directory / self.STATE_FILE).read_text(encoding="utf-8"))["source"]
        if saved != self.source:
            raise ValueError(f"Checkpoint was evaluated from {saved}, not {self.source}")

    def agent_factory(self) -> AgentFactory:
        return lambda: PPOAgent(self.model, self.encoder)


def _saved_encoder(snapshot: Mapping, device: torch.device) -> StateEncoder:
    """The input path of a saved PPO policy; B2 restores its classifier as trained."""
    options = snapshot["options"]
    level = belief_level(options)
    if level not in (B2, B3):
        return StateEncoder(level)
    module = B2Module(options, device, 0)
    module.restore(snapshot["b2"])
    if level == B3:
        vae = B3Module(options, device, 0, module)
        vae.restore(snapshot["b3"])
        return B3Encoder(module, vae)
    active = int(snapshot["rounds_trained"]) >= module.warmup_rounds
    return B2Encoder(module, lambda: active)
