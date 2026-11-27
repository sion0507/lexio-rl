"""Stage-2 evaluation pieces shared by the belief-level trainers (Spec 5-3 #43).

- ``oracle_reference`` option: the run whose final Oracle policy defines Oracle agreement
  (S2-Oracle seed 1, D-50). Every other stage-2 run lists it in ``depends_on``.
- ``GreedyReference``: the reference's argmax action on the actual hands (D-101).
- ``Stage2EvaluationHook``: the runner's final-evaluation hook; it observes every
  evaluated decision through the harness (D-97) and writes ``phase.csv`` and, for
  B1/B2, ``belief.csv`` (Smart context from the final evaluation, self-play context
  from the evaluated policy in every seat on the first evaluation deals, D-102).
"""
from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from lexio_rl.environment import Action
from lexio_rl.belief_metrics import BeliefAccuracy, BeliefSource
from lexio_rl.evaluation import DecisionRecord, evaluate
from lexio_rl.experiments.interfaces import TrainingContext
from lexio_rl.phase import PhaseObserver
from .belief_input import B1, B2, NONE, ORACLE, StateEncoder, belief_level
from .network import LexioActionScorer, encode_action

ORACLE_REFERENCE_OPTION = "oracle_reference"
# Checkpoint files of the trainers that can produce an Oracle reference.
REFERENCE_CHECKPOINTS = ("mc_q.pt", "sarsa.pt", "q_learning.pt")
PHASE_FILE = "phase.csv"
BELIEF_FILE = "belief.csv"
PROBE_FILE = "probe.csv"           # S2-B0: same columns as belief.csv, source b0_probe (D-104)
SMART = "Smart"
SELFPLAY_DEALS_OPTION = "belief_selfplay_deals"


def stage2_result_files(level: str) -> tuple[str, ...]:
    """Result files the final-evaluation hook of a belief level writes (D-100~D-102)."""
    if level == NONE:
        return ()
    return (PHASE_FILE, BELIEF_FILE) if level in (B1, B2) else (PHASE_FILE,)


def selfplay_deals(options: Mapping[str, Any], level: str) -> int | None:
    """B1/B2 need the number of evaluation deals of the self-play accuracy context."""
    value = options.get(SELFPLAY_DEALS_OPTION)
    if level not in (B1, B2):
        if value is not None:
            raise ValueError(f"{SELFPLAY_DEALS_OPTION} is only for belief levels b1 and b2")
        return None
    if value is None or int(value) <= 0:
        raise ValueError(f"Belief levels b1/b2 need a positive [trainer_options] {SELFPLAY_DEALS_OPTION}")
    return int(value)


def oracle_reference_run(context: TrainingContext, level: str) -> str | None:
    """Validate ``oracle_reference`` before training; None for stage-1 runs."""
    reference = context.options.get(ORACLE_REFERENCE_OPTION)
    if level == NONE:
        if reference is not None:
            raise ValueError(f"{ORACLE_REFERENCE_OPTION} is only for runs with a belief level")
        return None
    if not isinstance(reference, str) or not reference:
        raise ValueError(
            f"Stage-2 runs need [trainer_options] {ORACLE_REFERENCE_OPTION} = \"<S2-Oracle seed 1 run ID>\" "
            "(the Oracle agreement reference, D-50)"
        )
    if reference == context.run_id:
        if level != ORACLE:
            raise ValueError("Only the Oracle run itself can be its own Oracle agreement reference")
        return reference
    if reference not in context.dependency_checkpoints:
        raise ValueError(
            f"{context.run_id} needs the final checkpoint of {reference} (Oracle agreement reference). "
            f"Add {reference} to this run's depends_on in experiments/runs.csv"
        )
    return reference


class GreedyReference:
    """Argmax action of an Oracle-level scorer; deterministic even for sampling methods (D-101)."""

    def __init__(self, model: LexioActionScorer, encoder: StateEncoder) -> None:
        if encoder.level != ORACLE:
            raise ValueError("The Oracle agreement reference must be an Oracle-level policy")
        self.model = model
        self.encoder = encoder

    def __call__(self, record: DecisionRecord) -> Action:
        return self.choose(record.observation, record.legal_actions, record.true_hands)

    def choose(self, observation, legal_actions: Sequence[Action], true_hands) -> Action:
        self.model.eval()
        with torch.inference_mode():
            scores = self.model.score_actions(
                self.encoder.encode(observation, None, true_hands),
                [encode_action(action) for action in legal_actions],
            )
        return legal_actions[int(scores.argmax().item())]


def load_oracle_reference(directory: Path, device: torch.device) -> GreedyReference:
    """Rebuild the reference policy from another run's final checkpoint folder."""
    found = [name for name in REFERENCE_CHECKPOINTS if (directory / name).is_file()]
    if len(found) != 1:
        raise ValueError(f"Expected one trainer checkpoint in {directory}, found {found or 'none'}")
    snapshot = torch.load(directory / found[0], map_location="cpu", weights_only=True)
    options = snapshot["options"]
    if belief_level(options) != ORACLE:
        raise ValueError(f"{directory} is not an Oracle-level checkpoint; it cannot be the agreement reference")
    encoder = StateEncoder(ORACLE)
    model = LexioActionScorer(
        dim=int(options["model_dim"]), heads=int(options["attention_heads"]), belief_dim=encoder.dim,
    )
    model.load_state_dict(snapshot["model"])
    return GreedyReference(model.to(device).eval().requires_grad_(False), encoder)


class Stage2EvaluationHook:
    """Final-evaluation hook: observe decisions, then write the stage-2 result files."""

    def __init__(
        self,
        reference: Callable[[DecisionRecord], Action] | None,
        belief_sources: Mapping[str, BeliefSource] | None = None,
        agent_factory: Callable[[], Any] | None = None,
        num_players: int = 3,
        selfplay_deals: int | None = None,
        belief_file: str = BELIEF_FILE,
    ) -> None:
        self.phase = PhaseObserver(reference)
        self.accuracy = BeliefAccuracy(belief_sources) if belief_sources else None
        if self.accuracy is not None and (agent_factory is None or not selfplay_deals):
            raise ValueError("Belief accuracy needs the evaluated policy and self-play deals")
        self.agent_factory = agent_factory
        self.num_players = num_players
        self.selfplay_deals = selfplay_deals
        self.belief_file = belief_file
        self.result_files: tuple[str, ...] = (PHASE_FILE,) + ((belief_file,) if self.accuracy else ())

    def observe(self, record: DecisionRecord) -> None:
        self.phase(record)
        if self.accuracy is not None and record.opponent == SMART:
            self._add("smart", record)

    def _add(self, context: str, record: DecisionRecord) -> None:
        assert self.accuracy is not None
        self.accuracy.add(context, record.agent, record.observation, record.public_history, record.true_hands)

    def write(self, directory: Path) -> None:
        self.phase.write(directory / PHASE_FILE)
        if self.accuracy is None:
            return
        # Self-play context: the evaluated policy in every seat; seat rotation covers every
        # seat's decisions of the first `selfplay_deals` evaluation deals (D-37, D-102).
        with tempfile.TemporaryDirectory() as scratch:
            evaluate(self.agent_factory, [self.agent_factory], scratch, num_players=self.num_players,
                     num_deals=self.selfplay_deals, observer=lambda record: self._add("selfplay", record))
        self.accuracy.write(directory / self.belief_file)
