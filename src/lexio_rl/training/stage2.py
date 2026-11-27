"""Stage-2 evaluation pieces shared by the belief-level trainers (Spec 5-3 #43).

- ``oracle_reference`` option: the run whose final Oracle policy defines Oracle agreement
  (S2-Oracle seed 1, D-50). Every other stage-2 run lists it in ``depends_on``.
- ``GreedyReference``: the reference's argmax action on the actual hands (D-101).
- ``Stage2EvaluationHook``: the runner's final-evaluation hook; it observes every
  evaluated decision through the harness (D-97) and writes ``phase.csv``.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from lexio_rl.environment import Action
from lexio_rl.evaluation import DecisionRecord
from lexio_rl.experiments.interfaces import TrainingContext
from lexio_rl.phase import PhaseObserver
from .belief_input import NONE, ORACLE, StateEncoder, belief_level
from .network import LexioActionScorer, encode_action

ORACLE_REFERENCE_OPTION = "oracle_reference"
# Checkpoint files of the trainers that can produce an Oracle reference.
REFERENCE_CHECKPOINTS = ("mc_q.pt", "sarsa.pt", "q_learning.pt")
PHASE_FILE = "phase.csv"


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

    def __init__(self, reference: Callable[[DecisionRecord], Action] | None) -> None:
        self.phase = PhaseObserver(reference)
        self.result_files: tuple[str, ...] = (PHASE_FILE,)

    def observe(self, record: DecisionRecord) -> None:
        self.phase(record)

    def write(self, directory: Path) -> None:
        self.phase.write(directory / PHASE_FILE)
