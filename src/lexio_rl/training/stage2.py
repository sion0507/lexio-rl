"""Stage-2 pieces shared by the belief-level trainers (Spec 5-3 #43, 5-7 #47).

- ``BeliefTrainer``: the belief encoder, B2 classifier, curve belief accuracy, checkpoint
  entries and final-evaluation hook that MC Q/TD and PPO mix in (D-99~D-102).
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

import numpy as np
import torch

from lexio_rl.belief import baseline_owner_probabilities, tile_log_likelihood, true_owners
from lexio_rl.environment import Action, LexioEnv, Observation
from lexio_rl.belief_metrics import BeliefAccuracy, BeliefSource
from lexio_rl.evaluation import DecisionRecord, evaluate
from lexio_rl.experiments.interfaces import TrainingContext
from lexio_rl.phase import PhaseObserver
from lexio_rl.stage2_names import (
    B1_BASELINE_SOURCE, B2_CLASSIFIER_SOURCE, B3_VAE_SOURCE, BELIEF_FILE, LEVEL_LABELS, ORACLE_REFERENCE_OPTION,
    PHASE_FILE, RESULT_FILES, SELFPLAY_DEALS_OPTION,
)
from .b2 import B2Module, ClassifierInput
from .b3 import B3Module, frequency_probabilities
from .belief_input import B1, B2, B3, NONE, ORACLE, B2Encoder, B3Encoder, EncodedState, StateEncoder, belief_level
from .network import LexioActionScorer, encode_action

# Checkpoint files of the trainers that can produce an Oracle reference.
REFERENCE_CHECKPOINTS = ("mc_q.pt", "sarsa.pt", "q_learning.pt", "ppo.pt")
SMART = "Smart"


def stage2_result_files(level: str) -> tuple[str, ...]:
    """Result files the final-evaluation hook of a belief level writes (D-100~D-102)."""
    return () if level == NONE else RESULT_FILES[LEVEL_LABELS[level]]


def selfplay_deals(options: Mapping[str, Any], level: str) -> int | None:
    """B1/B2/B3 need the number of evaluation deals of the self-play accuracy context."""
    value = options.get(SELFPLAY_DEALS_OPTION)
    if level not in (B1, B2, B3):
        if value is not None:
            raise ValueError(f"{SELFPLAY_DEALS_OPTION} is only for belief levels b1, b2 and b3")
        return None
    if value is None or int(value) <= 0:
        raise ValueError(f"Belief levels b1/b2/b3 need a positive [trainer_options] {SELFPLAY_DEALS_OPTION}")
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


class BeliefTrainer:
    """Belief-level parts of a self-play trainer (D-99~D-102); stage 1 (``none``) changes nothing.

    The trainer provides ``context``, ``device``, ``rounds_trained``, ``model`` and
    ``agent_factory()``. Call ``_init_belief()`` before building the model (the B2
    classifier is initialized first) and ``_init_oracle_reference()`` after it.
    """

    supports_b3 = False   # B3's VAE steps with the policy; only PPO wires it (Spec 6 #61)

    def _init_belief(self) -> None:
        self.b2: B2Module | None = None
        self.b3: B3Module | None = None
        self.belief = self._make_encoder(belief_level(self.context.options))
        # B1/B2: deals of the self-play belief-accuracy context in belief.csv (D-102).
        self.belief_selfplay_deals = selfplay_deals(self.context.options, self.belief.level)
        # Curve belief accuracy: tile log-likelihood on self-play data since the last curve point.
        self._curve_log_likelihood = [0.0, 0]

    def _init_oracle_reference(self) -> None:
        # Oracle-agreement reference (S2-Oracle seed 1, D-101). Loaded now so a wrong or
        # missing reference stops the run before training, not after it.
        context = self.context
        self.oracle_reference = oracle_reference_run(context, self.belief.level)
        self._reference_policy = (
            load_oracle_reference(context.dependency_checkpoints[self.oracle_reference], self.device)
            if self.oracle_reference not in (None, context.run_id) else None
        )

    def _make_encoder(self, level: str) -> StateEncoder:
        if level == B3:
            if not self.supports_b3:
                raise ValueError("Belief level b3 is only wired into the PPO trainer")
            self.b2 = B2Module(self.context.options, self.device, self.context.seed)
            if self.b2.warmup_rounds:
                raise ValueError("B3 has no warmup (D-115); drop belief_warmup_rounds")
            self.b3 = B3Module(self.context.options, self.device, self.context.seed, self.b2)
            return B3Encoder(self.b2, self.b3)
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
        if level == B3:
            assert isinstance(self.belief, B3Encoder) and self.b2 is not None
            state, sample, owners = self.belief.encode_owners(observation, env.public_history())
            hands = env.true_hands()
            self.b2.collect(sample, observation, hands)
            probabilities = frequency_probabilities(observation, owners)
            actual = true_owners(observation, hands)
            unseen = actual >= 0
            self._add_curve_point(float(np.log(probabilities[unseen, actual[unseen]]).mean()))
            return state
        if level == B2:
            assert isinstance(self.belief, B2Encoder) and self.b2 is not None
            state, sample = self.belief.encode_sample(observation, env.public_history())
            hands = env.true_hands()
            self.b2.collect(sample, observation, hands)
            self._add_curve_point(tile_log_likelihood(self.b2.log_probabilities(sample).numpy(),
                                                      true_owners(observation, hands)))
            return state
        state = self.belief.encode_env(observation, env)
        if level == B1:
            owners = true_owners(observation, env.true_hands())
            unseen = owners >= 0
            # The actual owner holds the tile, so its share n_j / |U| is positive.
            baseline = baseline_owner_probabilities(observation)[unseen, owners[unseen]]
            self._add_curve_point(float(np.log(baseline).mean()))
        return state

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
        if self.belief.level not in (B1, B2, B3):
            return {}
        state = {"belief_curve": list(self._curve_log_likelihood)}
        if self.b2 is not None:
            state["b2"] = self.b2.state()
        if self.b3 is not None:
            state["b3"] = self.b3.state()
        return state

    def _restore_belief_state(self, snapshot) -> None:
        if self.belief.level not in (B1, B2, B3):
            return
        self._curve_log_likelihood = [float(snapshot["belief_curve"][0]), int(snapshot["belief_curve"][1])]
        if self.b2 is not None:
            self.b2.restore(snapshot["b2"])
        if self.b3 is not None:
            self.b3.restore(snapshot["b3"])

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
        if self.belief.level not in (B1, B2, B3):
            return Stage2EvaluationHook(reference)
        sources = {B1_BASELINE_SOURCE: lambda observation, history: baseline_owner_probabilities(observation)}
        if self.b2 is not None:
            sources[B2_CLASSIFIER_SOURCE] = self.b2.numpy_probabilities
        if self.b3 is not None:
            b3, noise = self.b3, torch.Generator().manual_seed(self.context.seed)   # its own stream: results unchanged

            def vae_frequencies(observation, history):
                owners = b3.sample_owners(ClassifierInput.build(observation, history), observation, history, noise)
                return frequency_probabilities(observation, owners)
            sources[B3_VAE_SOURCE] = vae_frequencies
        return Stage2EvaluationHook(
            reference, sources, self.agent_factory(), self.context.num_players, self.belief_selfplay_deals,
        )
