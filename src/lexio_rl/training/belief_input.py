"""Belief input path for the shared policy network (docs/spec/04-training.md 5절, Spec 5 #40).

A belief level adds a feature vector after the 381 public features; the extended
vector goes through the same public-information MLP (D-80). ``none`` produces
exactly the stage-1 tensors, so stage-1 checkpoints load unchanged (D-17).

The encoder is the only place that decides which inputs a level reads:
B1 reads the public history, Oracle reads the actual hands. Evaluation agents
declare the same needs to the harness (D-97).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from random import Random
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lexio_rl.belief import B1_DIM, ORACLE_DIM, b1_features, oracle_features
from lexio_rl.environment import LexioEnv, Observation, PublicHistory
from lexio_rl.stage2_names import B1, B2, B3, BELIEF_LEVELS, BELIEF_OPTION, LEVEL_LABELS, NONE, ORACLE
from .b2 import B2_DIM, B2_EXTRA_DIM, B2Module, ClassifierInput, b2_extra_features
from .b3 import B3_FEATURE_DIM, B3Module, b3_features
from .network import encode_observation

EncodedState = tuple[Tensor, Tensor]


def belief_level(options: Mapping[str, Any]) -> str:
    """The run's belief level from ``[trainer_options]``; stage-1 configs have none."""
    level = options.get(BELIEF_OPTION, NONE)
    if level not in BELIEF_LEVELS:
        raise ValueError(f"{BELIEF_OPTION} must be one of {', '.join(BELIEF_LEVELS)}, got {level!r}")
    return level


def comparable_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """Options as stored in a checkpoint; an explicit ``belief_level = "none"`` equals a stage-1 run."""
    result = dict(options)
    if result.get(BELIEF_OPTION) == NONE:
        del result[BELIEF_OPTION]
    return result


class StateEncoder:
    """Turns one decision into the network's (hand ids, public + belief) input."""

    def __init__(self, level: str = NONE) -> None:
        if level not in BELIEF_LEVELS:
            raise ValueError(f"Unknown belief level {level!r}")
        self.level = level

    @property
    def dim(self) -> int:
        return {NONE: 0, B1: B1_DIM, B2: B2_DIM, B3: B2_DIM + B3_FEATURE_DIM, ORACLE: ORACLE_DIM}[self.level]

    @property
    def wants_public_history(self) -> bool:
        return self.level in (B1, B2, B3)

    @property
    def privileged(self) -> bool:
        """Oracle reads the actual opponent hands (D-17); no other level ever does (D-04)."""
        return self.level == ORACLE

    def encode(
        self,
        observation: Observation,
        public_history: PublicHistory | None = None,
        true_hands: Sequence[Sequence[int]] | None = None,
        rng: Random | None = None,
    ) -> EncodedState:
        """``rng`` is the harness stream of the deciding seat; only sampling levels (B3) read it."""
        hand, public = encode_observation(observation)
        if self.level == NONE:
            return hand, public
        if self.level == ORACLE:
            if true_hands is None:
                raise ValueError("The Oracle level needs the actual hands")
            features = oracle_features(observation, true_hands)
        else:
            if public_history is None:
                raise ValueError(f"Belief level {self.level} needs the round's public history")
            features = b1_features(observation, public_history)
        return hand, torch.cat((public, torch.from_numpy(np.ascontiguousarray(features))))

    def encode_env(self, observation: Observation, env: LexioEnv) -> EncodedState:
        """Self-play: read only what this level needs from the running round."""
        return self.encode(
            observation,
            env.public_history() if self.wants_public_history else None,
            env.true_hands() if self.privileged else None,
        )


class B2Encoder(StateEncoder):
    """B2 input = [B1; classifier owner probabilities; expected counts] (D-102).

    While ``active()`` is false (warmup, Q-15) the classifier part is zero and the policy
    trains as with B1 features followed by zeros (D-36).
    """

    def __init__(self, module: B2Module, active: Callable[[], bool]) -> None:
        super().__init__(B2)
        self.module = module
        self.active = active

    def encode_sample(self, observation: Observation, public_history: PublicHistory | None) -> tuple[EncodedState, ClassifierInput]:
        if public_history is None:
            raise ValueError("Belief level b2 needs the round's public history")
        hand, public = encode_observation(observation)
        sample = ClassifierInput.build(observation, public_history)
        if self.active():
            extra = b2_extra_features(self.module.probabilities(sample))[0]
        else:
            extra = torch.zeros(B2_EXTRA_DIM, dtype=torch.float32)
        return (hand, torch.cat((public, sample.b1, extra))), sample

    def encode(self, observation, public_history=None, true_hands=None, rng=None) -> EncodedState:
        return self.encode_sample(observation, public_history)[0]


class B3Encoder(B2Encoder):
    """B3 input = [B2 input; 148 features of K VAE samples] (D-22). No warmup (D-115 like B2).

    Self-play samples with the run's own noise generator; evaluation seeds a generator from the
    deciding seat's harness RNG so a policy uses only the supplied randomness.
    """

    def __init__(self, module: B2Module, vae: B3Module) -> None:
        super().__init__(module, lambda: True)
        self.level = B3
        self.vae = vae

    def encode_owners(self, observation: Observation, public_history: PublicHistory | None,
                      generator: torch.Generator | None = None) -> tuple[EncodedState, ClassifierInput, np.ndarray]:
        (hand, public), sample = self.encode_sample(observation, public_history)
        owners = self.vae.sample_owners(sample, observation, public_history, generator)
        features = torch.from_numpy(b3_features(observation, owners))
        return (hand, torch.cat((public, features))), sample, owners

    def encode(self, observation, public_history=None, true_hands=None, rng=None) -> EncodedState:
        generator = None if rng is None else torch.Generator().manual_seed(rng.getrandbits(63))
        return self.encode_owners(observation, public_history, generator)[0]


NO_BELIEF = StateEncoder(NONE)


def configure_agent(agent: Any, encoder: StateEncoder) -> None:
    """Name the agent by level and declare its harness inputs; ``none`` leaves it as stage 1."""
    agent.encoder = encoder
    if encoder.level == NONE:
        return
    agent.name = f"{type(agent).name}-{LEVEL_LABELS[encoder.level]}"
    if encoder.wants_public_history:
        agent.wants_public_history = True
    if encoder.privileged:
        agent.privileged = True
