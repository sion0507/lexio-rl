"""B0 probing: the ``S2-B0`` run (Spec 5-5 #45, D-48, D-50, D-104).

The stage-1 B0 policy is rebuilt with its own trainer from its final checkpoint and stays
frozen. A linear probe on its state embedding learns per-tile owner probabilities from
B0 self-play (masked like B2, D-26). Then the official evaluation runs again with the
unchanged B0 agent, so ``eval.csv``/``eval_deals.csv.gz`` equal the stage-1 evaluation,
and the final-evaluation hook adds ``phase.csv`` and ``probe.csv``. The stage-1 run's
result folder and checkpoint are only read.

``total_rounds`` of the run is the number of probing self-play rounds.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from lexio_rl.belief import TILE_COUNT, true_owners, unseen_tiles
from lexio_rl.environment import MAX_OPPONENTS, LexioEnv, Observation, PublicHistory
from lexio_rl.experiments.interfaces import AgentFactory, TrainingContext
from lexio_rl.experiments.registry import get_trainer_factory
from lexio_rl.stage2_names import (
    B0_PROBE_SOURCE, LEVEL_B0, ORACLE_REFERENCE_OPTION, PROBE_FILE, RESULT_FILES, SELFPLAY_DEALS_OPTION,
)
from .b2 import classifier_loss, masked_log_probabilities, owner_probabilities
from .belief_input import NONE, belief_level
from .network import encode_observation
from .rng_state import restore_torch_rng, torch_rng_snapshot
from .stage2 import Stage2EvaluationHook, load_oracle_reference

CHECKPOINT_FILE = "b0_probe.pt"
CHECKPOINT_VERSION = 1
# Stage-1 trainer checkpoint file -> registry name of the trainer that wrote it.
STAGE1_CHECKPOINTS = {"mc_q.pt": "mc_q", "sarsa.pt": "sarsa", "q_learning.pt": "q_learning", "ppo.pt": "ppo"}
OPTIONS = (
    ORACLE_REFERENCE_OPTION, SELFPLAY_DEALS_OPTION,
    "probe_learning_rate", "probe_batch_size", "probe_buffer_capacity", "probe_updates_per_round",
)


def check_options(options: Mapping[str, Any]) -> None:
    """[trainer_options] check run by every command that reads the run list (D-75)."""
    unknown = sorted(set(options).difference(OPTIONS))
    missing = sorted(set(OPTIONS).difference(options))
    if unknown or missing:
        raise ValueError(
            "S2-B0 [trainer_options] must be exactly " + ", ".join(OPTIONS)
            + (f"; missing {', '.join(missing)}" if missing else "")
            + (f"; unknown {', '.join(unknown)}" if unknown else "")
        )
    counts = [int(options[key]) for key in (SELFPLAY_DEALS_OPTION, "probe_batch_size",
                                             "probe_buffer_capacity", "probe_updates_per_round")]
    if min(counts) <= 0 or float(options["probe_learning_rate"]) <= 0:
        raise ValueError("Invalid S2-B0 probe options")


def load_stage1_policy(directory: Path, context: TrainingContext) -> Any:
    """Rebuild the stage-1 trainer that wrote ``directory`` and load its final state."""
    found = [name for name in STAGE1_CHECKPOINTS if (directory / name).is_file()]
    if len(found) != 1:
        raise ValueError(f"Expected one stage-1 trainer checkpoint in {directory}, found {found or 'none'}")
    snapshot = torch.load(directory / found[0], map_location="cpu", weights_only=True)
    options = dict(snapshot["options"])
    if belief_level(options) != NONE:
        raise ValueError(f"{directory} has a belief level; B0 must be a stage-1 run")
    trainer = get_trainer_factory(STAGE1_CHECKPOINTS[found[0]])(replace(
        context, options=options, total_rounds=int(snapshot["total_rounds"]), dependency_checkpoints={},
        # A path the runner never uses for results, so no trainer writes beside them.
        log_dir=Path(context.log_dir) / "b0-policy",
    ))
    trainer.load(directory)
    return trainer


class B0ProbeTrainer:
    """Spec 3 Trainer protocol for S2-B0: probe training, then re-evaluation of frozen B0."""

    def __init__(self, context: TrainingContext) -> None:
        self.context = context
        options = context.options
        check_options(options)
        if context.total_rounds is None or context.total_rounds < 0:
            raise ValueError("S2-B0 needs the run's total_rounds (probing rounds) from the Spec 3 runner")
        self.oracle_reference = options[ORACLE_REFERENCE_OPTION]
        others = [run for run in context.dependency_checkpoints if run != self.oracle_reference]
        if self.oracle_reference not in context.dependency_checkpoints or len(others) != 1:
            raise ValueError(
                f"{context.run_id} needs exactly two runs in depends_on: its stage-1 B0 run and "
                f"{self.oracle_reference} (Oracle agreement reference)"
            )
        self.b0_run = others[0]
        self.selfplay_deals = int(options[SELFPLAY_DEALS_OPTION])
        self.learning_rate = float(options["probe_learning_rate"])
        self.batch_size = int(options["probe_batch_size"])
        self.capacity = int(options["probe_buffer_capacity"])
        self.updates_per_round = int(options["probe_updates_per_round"])
        self.device = torch.device(context.device)
        self.b0 = load_stage1_policy(context.dependency_checkpoints[self.b0_run], context)
        self.policy = self.b0.model.eval().requires_grad_(False)
        self.reference = load_oracle_reference(context.dependency_checkpoints[self.oracle_reference], self.device)
        torch.manual_seed(context.seed % (1 << 63))
        self.probe = nn.Linear(self.policy.dim, TILE_COUNT * MAX_OPPONENTS).to(self.device)
        self.optimizer = torch.optim.Adam(self.probe.parameters(), lr=self.learning_rate)
        self.buffer: deque[tuple[Tensor, Tensor, Tensor, Tensor]] = deque(maxlen=self.capacity)
        self.rng = Random(context.seed)
        self.rounds_trained = 0
        self.updates_done = 0
        self._curve_log_likelihood = [0.0, 0]

    # -- probe -------------------------------------------------------------

    @torch.no_grad()
    def embedding(self, observation: Observation) -> Tensor:
        return self.policy.state_embedding([encode_observation(observation)])[0].cpu()

    @staticmethod
    def _masks(observation: Observation) -> tuple[Tensor, Tensor]:
        return (torch.from_numpy(unseen_tiles(observation).astype(bool)),
                torch.from_numpy(observation.opponent_mask.astype(bool)))

    def _logits(self, embeddings: Tensor) -> Tensor:
        return self.probe(embeddings.to(self.device)).view(-1, TILE_COUNT, MAX_OPPONENTS)

    @torch.no_grad()
    def probabilities(self, observation: Observation, history: PublicHistory | None = None) -> np.ndarray:
        """Belief source for probe.csv: (60, 4) tile-major owner probabilities (float64)."""
        unseen, seats = self._masks(observation)
        logits = self._logits(self.embedding(observation)[None]).double()
        return owner_probabilities(logits, unseen[None].to(self.device), seats[None].to(self.device))[0].cpu().numpy()

    # -- self-play and updates ----------------------------------------------

    def _play_round(self) -> int:
        env = LexioEnv()
        observation = env.reset(self.context.num_players, seed=self.rng.getrandbits(64))
        make_agent = self.b0.agent_factory()
        agents = [make_agent() for _ in range(self.context.num_players)]
        decisions = 0
        while True:
            legal_actions = env.legal_actions()
            embedding = self.embedding(observation)
            unseen, seats = self._masks(observation)
            owners = torch.from_numpy(true_owners(observation, env.true_hands()))
            self.buffer.append((embedding, unseen, seats, owners))
            with torch.no_grad():
                log_probabilities = masked_log_probabilities(self._logits(embedding[None]).double(),
                                                             seats[None].to(self.device))[0].cpu()
            chosen = log_probabilities[unseen, owners[unseen]]
            self._curve_log_likelihood[0] += float(chosen.mean())
            self._curve_log_likelihood[1] += 1
            # The frozen B0 evaluation agent plays every seat (greedy / argmax ignore the RNG).
            action = agents[observation.seat].select_action(observation, legal_actions, self.rng)
            decisions += 1
            outcome = env.step(action)
            if outcome.done:
                return decisions
            observation = outcome.observation

    def _update(self) -> float:
        batch = self.rng.sample(list(self.buffer), min(self.batch_size, len(self.buffer)))
        embeddings, unseen, seats, owners = (torch.stack(column).to(self.device) for column in zip(*batch))
        self.probe.train()
        loss = classifier_loss(self._logits(embeddings), unseen, seats, owners)
        if not torch.isfinite(loss):
            raise FloatingPointError("B0 probe loss is not finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates_done += 1
        return float(loss.detach().item())

    def train(self, num_rounds: int) -> Mapping[str, float]:
        if num_rounds < 0:
            raise ValueError("num_rounds must be nonnegative")
        decisions = 0
        losses: list[float] = []
        for _ in range(num_rounds):
            decisions += self._play_round()
            self.rounds_trained += 1
            for _ in range(self.updates_per_round):
                losses.append(self._update())
        return {
            "probe_loss": sum(losses) / len(losses) if losses else 0.0,
            "probe_updates": float(len(losses)),
            "probe_decisions_per_round": decisions / max(num_rounds, 1),
        }

    def belief_accuracy(self) -> float | None:
        """curve.csv: probe tile log-likelihood on self-play since the previous curve point."""
        total, count = self._curve_log_likelihood
        self._curve_log_likelihood = [0.0, 0]
        return total / count if count else None

    # -- persistence -------------------------------------------------------

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        snapshot = {
            "version": CHECKPOINT_VERSION, "options": dict(self.context.options),
            "total_rounds": int(self.context.total_rounds), "b0_run": self.b0_run,
            "probe": self.probe.state_dict(), "optimizer": self.optimizer.state_dict(),
            "buffer": list(self.buffer), "rng": self.rng.getstate(), **torch_rng_snapshot(self.device),
            "rounds_trained": self.rounds_trained, "updates_done": self.updates_done,
            "curve": list(self._curve_log_likelihood),
        }
        temporary = directory / (CHECKPOINT_FILE + ".tmp")
        torch.save(snapshot, temporary)
        temporary.replace(directory / CHECKPOINT_FILE)

    def load(self, directory: Path) -> None:
        snapshot = torch.load(directory / CHECKPOINT_FILE, map_location="cpu", weights_only=True)
        if snapshot.get("version") != CHECKPOINT_VERSION:
            raise ValueError("Unsupported B0 probe checkpoint version")
        if (snapshot["options"] != dict(self.context.options) or snapshot["b0_run"] != self.b0_run
                or snapshot["total_rounds"] != int(self.context.total_rounds)):
            raise ValueError("Checkpoint configuration differs from this run")
        self.probe.load_state_dict(snapshot["probe"])
        self.optimizer.load_state_dict(snapshot["optimizer"])
        for slot in self.optimizer.state.values():
            for key, value in slot.items():
                if isinstance(value, Tensor):
                    slot[key] = value.to(self.device)
        self.buffer = deque((tuple(item) for item in snapshot["buffer"]), maxlen=self.capacity)
        self.rng.setstate(snapshot["rng"])
        restore_torch_rng(self.device, snapshot)
        self.rounds_trained = int(snapshot["rounds_trained"])
        self.updates_done = int(snapshot["updates_done"])
        self._curve_log_likelihood = [float(snapshot["curve"][0]), int(snapshot["curve"][1])]

    # -- evaluation ----------------------------------------------------------

    def agent_factory(self) -> AgentFactory:
        """The unchanged stage-1 evaluation agent: results equal the stage-1 evaluation."""
        return self.b0.agent_factory()

    @staticmethod
    def final_result_files(options: Mapping[str, object]) -> tuple[str, ...]:
        return RESULT_FILES[LEVEL_B0]

    def final_evaluation_hook(self) -> Stage2EvaluationHook:
        return Stage2EvaluationHook(
            self.reference, {B0_PROBE_SOURCE: self.probabilities}, self.agent_factory(),
            self.context.num_players, self.selfplay_deals, belief_file=PROBE_FILE,
        )
