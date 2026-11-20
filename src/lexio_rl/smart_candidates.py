"""Experimental policies. D-44 SmartAgent is deliberately left unchanged."""

from collections.abc import Sequence
from dataclasses import dataclass
from random import Random

from ._legacy_agents import SmartAgent, _decompose, _lowest
from .environment import Action, ActionKind, Observation


class OriginalSmartAgent(SmartAgent):
    name = "SmartOriginal-v1"


def two_count(tiles: Sequence[int]) -> int:
    return sum(4 <= tile < 8 for tile in tiles)


def weighted_count(tiles: Sequence[int]) -> int:
    return len(tiles) * 2 ** two_count(tiles)


@dataclass(frozen=True)
class ExperimentalSmartAgent:
    """Fixed ablations, without hidden information, state, or search.

    A: within three tiles of an opponent finishing, use the weakest legal
    response even if it breaks decomposition.
    B: within the original decomposition, spend a 2 when weighted exposure
    is >=24 and the original choice removes <25%, or an opponent is urgent.
    C: combine both. D: C plus a weakest-response fallback on every original
    pass with a legal play. Risk choices must halve exposure; spend the fewest 2s,
    then play the largest group, lowest rank, ascending tile IDs.
    """

    variant: str

    def __post_init__(self) -> None:
        if self.variant not in ("A", "B", "C", "D"):
            raise ValueError("variant must be A, B, C, or D")

    @property
    def name(self) -> str:
        return f"Smart{self.variant}-v1"

    def select_action(
        self, observation: Observation, legal_actions: Sequence[Action], rng: Random
    ) -> Action:
        original = SmartAgent().select_action(observation, legal_actions, rng)
        hand = tuple(tile for tile, present in enumerate(observation.hand) if present)
        if len(original.tiles) == len(hand):
            return original
        plays = [action for action in legal_actions if action.kind != ActionKind.PASS]
        urgent = any(
            remaining <= 3 for remaining, active
            in zip(observation.opponent_remaining_counts, observation.opponent_mask) if active
        )
        emergency = (urgent and self.variant in ("A", "C", "D")) or (
            self.variant == "D" and original.kind == ActionKind.PASS and bool(plays)
        )
        choice = original
        if emergency and not observation.is_leading and plays:
            choice = min(plays, key=_lowest)
        if self.variant in ("B", "C", "D") and two_count(hand):
            groups = _decompose(observation)
            pool = plays if emergency else [action for action in plays if (action.kind, action.tiles) in groups]
            exposure = weighted_count(hand)

            def after(action: Action) -> int:
                return (len(hand) - len(action.tiles)) * 2 ** (two_count(hand) - two_count(action.tiles))

            risk_trigger = urgent or (exposure >= 24 and after(choice) * 4 > exposure * 3)
            risks = [action for action in pool if two_count(action.tiles) and after(action) * 2 <= exposure]
            if risk_trigger and risks:
                choice = min(risks, key=lambda action: (
                    two_count(action.tiles), -len(action.tiles), action.rank_key, action.tiles,
                ))
        return choice
