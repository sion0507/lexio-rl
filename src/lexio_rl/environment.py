from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from operator import index

import numpy as np
from numpy.typing import NDArray

from ._round import Round
from ._tiles import NUMBER_COUNT, TILE_COUNT, deal_hands, single_rank


class ActionKind(IntEnum):
    SINGLE = 0
    PAIR = 1
    TRIPLE = 2
    STRAIGHT = 3
    FLUSH = 4
    FULL_HOUSE = 5
    FOUR_OF_A_KIND = 6
    STRAIGHT_FLUSH = 7
    PASS = 8


@dataclass(frozen=True, eq=False)
class ActionFeatures:
    tiles: NDArray[np.int8]
    kind: NDArray[np.int8]
    representative_number: NDArray[np.int8]
    remaining_count: int


@dataclass(frozen=True)
class Action:
    tiles: tuple[int, ...]
    kind: ActionKind
    rank_key: tuple[int, ...]
    features: ActionFeatures = field(compare=False)


@dataclass(frozen=True, eq=False)
class Observation:
    seat: int
    hand: NDArray[np.int8]


@dataclass(frozen=True, eq=False)
class StepResult:
    observation: Observation | None
    done: bool
    scores: tuple[int, ...] | None
    rewards: tuple[float, ...]


class LexioEnv:
    """A turn-based, singles-only Lexio round for three to five seats."""

    def __init__(self) -> None:
        self._round: Round | None = None

    def reset(
        self,
        num_players: int,
        seed: int | None = None,
        *,
        hands: Sequence[Sequence[int]] | None = None,
    ) -> Observation:
        """Start a round from a shuffled deck or a complete deal in seat order."""
        round_state = Round(deal_hands(num_players, seed, hands))
        self._round = round_state
        seat = round_state.current_player
        assert seat is not None
        return self._observation(round_state, seat)

    @property
    def current_player(self) -> int | None:
        """Return the zero-based seat to act, or None outside an active round."""
        return self._round.current_player if self._round is not None else None

    def legal_actions(self) -> tuple[Action, ...]:
        """Return singles in ascending rank order, followed by pass when legal."""
        round_state = self._require_round()
        seat = round_state.current_player
        if seat is None:
            return ()
        remaining = len(round_state.hands[seat])
        return tuple(_encode_action(tile, remaining) for tile in round_state.legal_plays())

    def step(self, action: Action) -> StepResult:
        """Play a legal action and return the next seat's observation."""
        round_state = self._require_round()
        if action.kind == ActionKind.PASS and not action.tiles:
            round_state.play(None)
        elif action.kind == ActionKind.SINGLE and len(action.tiles) == 1:
            try:
                tile = index(action.tiles[0])
            except TypeError as exc:
                raise ValueError("Tile IDs must be integers") from exc
            round_state.play(tile)
        else:
            raise ValueError("Expected a single or pass action")

        seat = round_state.current_player
        if seat is None:
            scores = round_state.scores()
            scale = (round_state.num_players - 1) * round_state.hand_size
            return StepResult(None, True, scores, tuple(score / scale for score in scores))
        observation = self._observation(round_state, seat)
        return StepResult(observation, False, None, (0.0,) * round_state.num_players)

    def _require_round(self) -> Round:
        if self._round is None:
            raise RuntimeError("Call reset before playing a round")
        return self._round

    @staticmethod
    def _observation(round_state: Round, seat: int) -> Observation:
        return Observation(seat, _indicator(TILE_COUNT, round_state.hands[seat]))


def _encode_action(tile: int | None, remaining: int) -> Action:
    tiles: tuple[int, ...]
    rank_key: tuple[int, ...]
    representative_indices: tuple[int, ...]
    if tile is None:
        tiles = ()
        kind = ActionKind.PASS
        rank_key = ()
        representative_indices = ()
    else:
        tiles = (tile,)
        kind = ActionKind.SINGLE
        number_rank, suit_rank = single_rank(tile)
        rank_key = (number_rank, suit_rank)
        representative_indices = (number_rank,)

    features = ActionFeatures(
        tiles=_indicator(TILE_COUNT, tiles),
        kind=_indicator(len(ActionKind), (kind,)),
        representative_number=_indicator(NUMBER_COUNT, representative_indices),
        remaining_count=remaining - len(tiles),
    )
    return Action(tiles, kind, rank_key, features)


def _indicator(size: int, indices: Collection[int]) -> NDArray[np.int8]:
    vector = np.zeros(size, dtype=np.int8)
    vector[list(indices)] = 1
    return vector
