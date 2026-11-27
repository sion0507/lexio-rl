"""Monte Carlo Q (DMC-style) self-play trainer for the Spec 3 runner.

Every decision by a seat receives that seat's final normalized round reward.
There is no TD bootstrap or target network. Evaluation is always greedy.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch import Tensor, nn

from lexio_rl.belief import baseline_owner_probabilities, tile_log_likelihood, true_owners
from lexio_rl.environment import Action, LexioEnv, Observation, PublicHistory
from lexio_rl.experiments.interfaces import AgentFactory, TrainingContext
from lexio_rl.stage2_names import B1_BASELINE_SOURCE, B2_CLASSIFIER_SOURCE
from .b2 import B2Module
from .belief_input import (
    B1, B2, NO_BELIEF, NONE, B2Encoder, EncodedState, StateEncoder, belief_level, comparable_options,
    configure_agent,
)
from .network import LexioActionScorer, encode_action
from .rng_state import restore_torch_rng, torch_rng_snapshot
from .stage2 import (
    GreedyReference, Stage2EvaluationHook, load_oracle_reference, oracle_reference_run, selfplay_deals,
    stage2_result_files,
)

CHECKPOINT_FILE = "mc_q.pt"


@dataclass(frozen=True)
class Experience:
    hand: Tensor
    public: Tensor
    action: Tensor
    target: float


def mc_targets(
    trajectories: Sequence[Sequence[tuple[Tensor, Tensor, Tensor]]],
    rewards: Sequence[float],
) -> list[Experience]:
    """All turns of one seat share that seat's terminal settlement reward."""
    if len(trajectories) != len(rewards):
        raise ValueError("Expected a terminal reward for every seat")
    return [
        Experience(hand, public, action, float(reward))
        for decisions, reward in zip(trajectories, rewards)
        for hand, public, action in decisions
    ]


class MonteCarloQAgent:
    name = "MC Q"

    def __init__(self, model: LexioActionScorer, encoder: StateEncoder = NO_BELIEF) -> None:
        self.model = model
        # Belief levels rename the agent and declare the harness inputs they need (D-97).
        configure_agent(self, encoder)

    def _scores(
        self, observation: Observation, legal_actions: Sequence[Action],
        public_history: PublicHistory | None, true_hands: Sequence[Sequence[int]] | None,
    ) -> Tensor:
        self.model.eval()
        with torch.inference_mode():
            return self.model.score_actions(
                self.encoder.encode(observation, public_history, true_hands),
                [encode_action(action) for action in legal_actions],
            )

    def select_action(
        self, observation: Observation, legal_actions: Sequence[Action], rng: Random,
        *, public_history: PublicHistory | None = None,
        true_hands: Sequence[Sequence[int]] | None = None,
    ) -> Action:
        """Greedy action selection for evaluation; rng is intentionally unused."""
        if not legal_actions:
            raise ValueError("No legal actions")
        scores = self._scores(observation, legal_actions, public_history, true_hands)
        return legal_actions[int(scores.argmax().item())]


class MonteCarloQTrainer:
    """Spec 3's TrainingContext/Trainer protocol implementation."""

    def __init__(self, context: TrainingContext) -> None:
        self.context = context
        options = context.options
        required = {
            "model_dim", "attention_heads", "learning_rate", "buffer_capacity",
            "batch_size", "updates_per_round",
            "epsilon_start", "epsilon_end", "decay_fraction",
        }
        missing = sorted(required.difference(options))
        if missing:
            raise ValueError(
                "MC Q requires explicit [trainer_options] values: " + ", ".join(missing)
            )
        if "planned_rounds" in options:
            raise ValueError(
                "planned_rounds is not a trainer option: the epsilon schedule uses the "
                "run's total_rounds (D-79). Remove it from [trainer_options]"
            )
        if context.total_rounds is None or context.total_rounds < 0:
            raise ValueError("MC Q requires the run's total_rounds from the Spec 3 runner")
        self.device = torch.device(context.device)
        self.rng = Random(context.seed)
        torch.manual_seed(context.seed % (1 << 63))
        self.b2: B2Module | None = None
        self.belief = self._make_encoder(belief_level(options))
        # B1/B2: deals of the self-play belief-accuracy context in belief.csv (D-102).
        self.belief_selfplay_deals = selfplay_deals(options, self.belief.level)
        # Curve belief accuracy: tile log-likelihood on self-play data since the last curve point.
        self._curve_log_likelihood = [0.0, 0]
        self.model = LexioActionScorer(
            dim=int(options["model_dim"]),
            heads=int(options["attention_heads"]),
            belief_dim=self.belief.dim,
        ).to(self.device)
        # Stage 2: Oracle-agreement reference (S2-Oracle seed 1, D-101). Loaded now so a
        # wrong or missing reference stops the run before training, not after it.
        self.oracle_reference = oracle_reference_run(context, self.belief.level)
        self._reference_policy = (
            load_oracle_reference(context.dependency_checkpoints[self.oracle_reference], self.device)
            if self.oracle_reference not in (None, context.run_id) else None
        )
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=float(options["learning_rate"])
        )
        self.capacity = int(options["buffer_capacity"])
        self.batch_size = int(options["batch_size"])
        self.updates_per_round = int(options["updates_per_round"])
        self.total_rounds = int(context.total_rounds)
        self.epsilon_start = float(options["epsilon_start"])
        self.epsilon_end = float(options["epsilon_end"])
        self.decay_fraction = float(options["decay_fraction"])
        if (
            min(self.capacity, self.batch_size, self.updates_per_round) <= 0
            or not 0 <= self.epsilon_start <= 1
            or not 0 <= self.epsilon_end <= 1
            or not 0 < self.decay_fraction <= 1
        ):
            raise ValueError("Invalid MC Q training options")
        self.buffer: deque[Experience] = deque(maxlen=self.capacity)
        self.rounds_trained = 0
        self.updates_done = 0

    def _make_encoder(self, level: str) -> StateEncoder:
        if level == B2:
            self.b2 = B2Module(self.context.options, self.device, self.context.seed)
            # The warmup rounds count toward total_rounds (D-36).
            return B2Encoder(self.b2, lambda: self.rounds_trained >= self.b2.warmup_rounds)
        return StateEncoder(level)

    def _encode_decision(self, observation: Observation, env: LexioEnv) -> EncodedState:
        """The policy input the acting seat sees now; stored as is for updates (D-99).

        B1/B2 also track the curve's belief log-likelihood; B2 collects the classifier's
        (input, actual owners) sample from every seat's decision (D-27).
        """
        level = self.belief.level
        if level == B2:
            assert isinstance(self.belief, B2Encoder) and self.b2 is not None
            state, sample = self.belief.encode_sample(observation, env.public_history())
            hands = env.true_hands()
            self.b2.collect(sample, observation, hands)
            self._track(self.b2.log_probabilities(sample).numpy(), observation, hands)
            return state
        state = self.belief.encode_env(observation, env)
        if level == B1:
            owners = true_owners(observation, env.true_hands())
            unseen = owners >= 0
            # The actual owner holds the tile, so its share n_j / |U| is positive.
            baseline = baseline_owner_probabilities(observation)[unseen, owners[unseen]]
            self._add_curve_point(float(np.log(baseline).mean()))
        return state

    def _track(self, log_probabilities, observation: Observation, hands) -> None:
        self._add_curve_point(tile_log_likelihood(log_probabilities, true_owners(observation, hands)))

    def _add_curve_point(self, log_likelihood: float) -> None:
        self._curve_log_likelihood[0] += log_likelihood
        self._curve_log_likelihood[1] += 1

    def belief_accuracy(self) -> float | None:
        """curve.csv belief accuracy: mean tile log-likelihood since the previous curve point."""
        total, count = self._curve_log_likelihood
        self._curve_log_likelihood = [0.0, 0]
        return total / count if count else None

    def _belief_state(self) -> dict:
        """Extra checkpoint entries of belief levels; empty for stage 1 (unchanged checkpoints)."""
        if self.belief.level not in (B1, B2):
            return {}
        state = {"belief_curve": list(self._curve_log_likelihood)}
        if self.b2 is not None:
            state["b2"] = self.b2.state()
        return state

    def _restore_belief_state(self, snapshot) -> None:
        if self.belief.level not in (B1, B2):
            return
        self._curve_log_likelihood = [float(snapshot["belief_curve"][0]), int(snapshot["belief_curve"][1])]
        if self.b2 is not None:
            self.b2.restore(snapshot["b2"])

    @property
    def epsilon(self) -> float:
        """Linear decay over decay_fraction of this run's total_rounds, then constant."""
        window = self.total_rounds * self.decay_fraction
        fraction = 1.0 if window <= 0 else min(1.0, self.rounds_trained / window)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def _training_action(self, state: EncodedState, actions: Sequence[Action]) -> Action:
        if self.rng.random() < self.epsilon:
            return self.rng.choice(actions)
        self.model.eval()
        with torch.no_grad():
            scores = self.model.score_actions(
                state,
                [encode_action(action) for action in actions],
            )
        return actions[int(scores.argmax().item())]

    def _play_round(self) -> int:
        env = LexioEnv()
        observation = env.reset(
            self.context.num_players, seed=self.rng.getrandbits(64)
        )
        trajectories: list[list[tuple[Tensor, Tensor, Tensor]]] = [
            [] for _ in range(self.context.num_players)
        ]
        while True:
            seat = observation.seat
            legal_actions = env.legal_actions()
            hand, public = self._encode_decision(observation, env)
            action = self._training_action((hand, public), legal_actions)
            trajectories[seat].append((hand, public, encode_action(action)))
            outcome = env.step(action)
            if outcome.done:
                self.buffer.extend(mc_targets(trajectories, outcome.rewards))
                return sum(len(decisions) for decisions in trajectories)
            assert outcome.observation is not None
            observation = outcome.observation

    def _update(self) -> float:
        batch = self.rng.sample(
            list(self.buffer), min(self.batch_size, len(self.buffer))
        )
        self.model.train()
        predictions = self.model(
            [(item.hand, item.public) for item in batch],
            [item.action for item in batch],
        )
        targets = torch.tensor(
            [item.target for item in batch], dtype=torch.float32,
            device=self.device,
        )
        loss = nn.functional.mse_loss(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("MC Q loss is not finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates_done += 1
        return float(loss.detach().item())

    def train(self, num_rounds: int) -> Mapping[str, float]:
        if num_rounds < 0:
            raise ValueError("num_rounds must be nonnegative")
        total_decisions = 0
        losses: list[float] = []
        belief_losses: list[float] = []
        for _ in range(num_rounds):
            total_decisions += self._play_round()
            self.rounds_trained += 1
            for _ in range(self.updates_per_round):
                if self.buffer:
                    losses.append(self._update())
                    # B2: the classifier steps in the same iteration with its own optimizer.
                    if self.b2 is not None and self.b2.buffer:
                        belief_losses.append(self.b2.update())
        stats = {
            "mc_q_loss": sum(losses) / len(losses) if losses else 0.0,
            "mc_q_epsilon": self.epsilon,
            "mc_q_buffer_size": float(len(self.buffer)),
            "mc_q_decisions_per_round": total_decisions / max(num_rounds, 1),
            "mc_q_updates": float(len(losses)),
        }
        if self.b2 is not None:
            stats["b2_classifier_loss"] = sum(belief_losses) / len(belief_losses) if belief_losses else 0.0
            stats["b2_classifier_updates"] = float(len(belief_losses))
        return stats

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        snapshot = {
            "version": 1,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "buffer": [
                (item.hand, item.public, item.action, item.target)
                for item in self.buffer
            ],
            "rng": self.rng.getstate(),
            **torch_rng_snapshot(self.device),
            "rounds_trained": self.rounds_trained,
            "updates_done": self.updates_done,
            "options": dict(self.context.options),
            "total_rounds": self.total_rounds,
            **self._belief_state(),
        }
        torch.save(snapshot, directory / CHECKPOINT_FILE)

    def load(self, directory: Path) -> None:
        snapshot = torch.load(
            directory / CHECKPOINT_FILE, map_location="cpu", weights_only=True
        )
        if snapshot["version"] != 1:
            raise ValueError("Unsupported MC Q checkpoint version")
        if comparable_options(snapshot["options"]) != comparable_options(self.context.options):
            raise ValueError("Checkpoint options differ from the run configuration")
        if snapshot["total_rounds"] != self.total_rounds:
            raise ValueError(
                "Checkpoint total_rounds differs from this run; the epsilon schedule would change"
            )
        self.model.load_state_dict(snapshot["model"])
        self.optimizer.load_state_dict(snapshot["optimizer"])
        for slot in self.optimizer.state.values():
            for key, value in slot.items():
                if isinstance(value, Tensor):
                    slot[key] = value.to(self.device)
        self.buffer = deque(
            (Experience(*item) for item in snapshot["buffer"]),
            maxlen=self.capacity,
        )
        self.rng.setstate(snapshot["rng"])
        restore_torch_rng(self.device, snapshot)
        self.rounds_trained = int(snapshot["rounds_trained"])
        self.updates_done = int(snapshot["updates_done"])
        self._restore_belief_state(snapshot)

    def agent_factory(self) -> AgentFactory:
        # A fresh agent wrapper is required for each evaluated seat.
        return lambda: MonteCarloQAgent(self.model, self.belief)

    @staticmethod
    def final_result_files(options: Mapping[str, object]) -> tuple[str, ...]:
        """Files the final-evaluation hook writes, known before building the trainer."""
        return stage2_result_files(belief_level(options))

    def final_evaluation_hook(self) -> Stage2EvaluationHook | None:
        """Stage-2 runs add phase.csv to the final evaluation (Spec 5-3); stage 1 adds nothing."""
        if self.belief.level == NONE:
            return None
        reference = self._reference_policy
        if self.oracle_reference == self.context.run_id:
            reference = GreedyReference(self.model, self.belief)   # S2-Oracle seed 1 itself
        if self.belief.level not in (B1, B2):
            return Stage2EvaluationHook(reference)
        sources = {B1_BASELINE_SOURCE: lambda observation, history: baseline_owner_probabilities(observation)}
        if self.b2 is not None:
            sources[B2_CLASSIFIER_SOURCE] = self.b2.numpy_probabilities
        return Stage2EvaluationHook(
            reference, sources, self.agent_factory(), self.context.num_players, self.belief_selfplay_deals,
        )
