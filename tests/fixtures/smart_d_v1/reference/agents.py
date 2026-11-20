from collections.abc import Sequence
from dataclasses import dataclass
from random import Random
from typing import Protocol

from ._combinations import Combination, combinations_for_hand
from ._tiles import MAX_NUMBERS
from .environment import Action, ActionKind, Observation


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


def _lowest(action: Action) -> tuple:
    return len(action.tiles), action.rank_key, action.tiles


class GreedyAgent:
    """Play the lowest single when leading, otherwise the lowest winning play."""

    name = "Greedy"

    def select_action(
        self, observation: Observation, legal_actions: Sequence[Action], rng: Random
    ) -> Action:
        plays = [action for action in legal_actions if action.kind != ActionKind.PASS]
        if observation.is_leading:
            plays = [action for action in plays if action.kind == ActionKind.SINGLE]
        if plays:
            return min(plays, key=_lowest)
        return next(action for action in legal_actions if action.kind == ActionKind.PASS)


def _decompose(observation: Observation) -> set[tuple[ActionKind, tuple[int, ...]]]:
    """Use the rule engine on the observed hand, never hidden hands or an environment."""
    remaining = {tile for tile, present in enumerate(observation.hand) if present}
    players = 3 + observation.num_players_one_hot.tolist().index(1)
    groups = set()
    for size in (5, 3, 2, 1):
        while True:
            candidates = list(combinations_for_hand(remaining, (size,), MAX_NUMBERS[players]))
            if not candidates:
                break

            def priority(group: Combination) -> tuple:
                return (-int(group.kind) if size == 5 else 0, group.rank_key, tuple(sorted(group.tiles)))

            chosen = min(candidates, key=priority)
            groups.add((chosen.kind, tuple(sorted(chosen.tiles))))
            remaining.difference_update(chosen.tiles)
    return groups


@dataclass(frozen=True)
class SmartAgent:
    """D-44 conservative decomposition policy; thresholds are explicit settings."""

    opponent_threshold: int = 3
    own_threshold: int = 4
    name = "Smart"

    def __post_init__(self) -> None:
        for threshold in (self.opponent_threshold, self.own_threshold):
            if not isinstance(threshold, int) or threshold < 0:
                raise ValueError("Smart thresholds must be nonnegative integers")

    def select_action(
        self, observation: Observation, legal_actions: Sequence[Action], rng: Random
    ) -> Action:
        hand_size = int(observation.hand.sum())
        finishing = [action for action in legal_actions if len(action.tiles) == hand_size]
        if finishing:
            return min(finishing, key=_lowest)
        groups = _decompose(observation)
        plays = [action for action in legal_actions if (action.kind, action.tiles) in groups]
        if observation.is_leading:
            ordinary = [action for action in plays if all(tile >= 8 for tile in action.tiles)]
            if ordinary:
                return min(ordinary, key=lambda action: (-len(action.tiles), action.rank_key, action.tiles))
            return min(plays, key=_lowest)
        urgent = hand_size <= self.own_threshold or any(
            count <= self.opponent_threshold
            for count, active in zip(observation.opponent_remaining_counts, observation.opponent_mask)
            if active
        )
        allowed = [action for action in plays if urgent or all(tile >= 8 for tile in action.tiles)]
        if allowed:
            return min(allowed, key=_lowest)
        return next(action for action in legal_actions if action.kind == ActionKind.PASS)
