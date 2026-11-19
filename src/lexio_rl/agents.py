from collections.abc import Sequence
from random import Random
from typing import Protocol

from .environment import Action, Observation


class Agent(Protocol):
    """A partial-information policy; the harness owns its random stream."""

    @property
    def name(self) -> str: ...

    def select_action(
        self, observation: Observation, legal_actions: Sequence[Action], rng: Random
    ) -> Action: ...


class RandomAgent:
    """Choose uniformly from all legal actions, including pass."""

    name = "Random"

    def select_action(
        self, observation: Observation, legal_actions: Sequence[Action], rng: Random
    ) -> Action:
        if not legal_actions:
            raise ValueError("RandomAgent needs at least one legal action")
        return rng.choice(legal_actions)
