from collections.abc import Collection, Sequence
from copy import copy
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Self

import numpy as np
from numpy.typing import NDArray

from ._round import Round
from ._tiles import NUMBER_COUNT, TILE_COUNT, as_tile_id, deal_hands, single_rank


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
    """A move identified by its kind and tile IDs."""

    tiles: tuple[int, ...]
    kind: ActionKind
    rank_key: tuple[int, ...] = field(compare=False)
    features: ActionFeatures = field(compare=False)


@dataclass(frozen=True)
class PublicMove:
    """One public action by a zero-based seat, including passes."""

    seat: int
    kind: ActionKind
    tiles: tuple[int, ...]


@dataclass(frozen=True)
class PublicHistory:
    """The starting seat and every public move in round order."""

    num_players: int
    starting_player: int
    moves: tuple[PublicMove, ...] = ()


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
        self._moves: list[PublicMove] = []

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
        self._moves.clear()
        seat = round_state.current_player
        assert seat is not None
        return self._observation(round_state, seat)

    @property
    def current_player(self) -> int | None:
        """Return the zero-based seat to act, or None outside an active round."""
        return self._round.current_player if self._round is not None else None

    def true_hands(self) -> tuple[tuple[int, ...], ...]:
        """Return the current hands as sorted tile IDs in seat order."""
        round_state = self._require_round()
        return tuple(tuple(sorted(round_state.hand(seat))) for seat in range(round_state.num_players))

    def public_history(self) -> PublicHistory:
        """Return an immutable snapshot of the round's public moves."""
        round_state = self._require_round()
        return PublicHistory(round_state.num_players, round_state.starting_player, tuple(self._moves))

    @classmethod
    def from_sample(cls, public_history: PublicHistory, hands: Sequence[Sequence[int]]) -> Self:
        """Rebuild a round from its public history and current hands in seat order."""
        if len(hands) != public_history.num_players:
            raise ValueError("Expected one sampled hand per seat")

        initial_hands = [list(hand) for hand in hands]
        for move in public_history.moves:
            if not 0 <= move.seat < public_history.num_players:
                raise ValueError(f"Invalid seat in public history: {move.seat}")
            initial_hands[move.seat].extend(move.tiles)

        env = cls()
        env.reset(public_history.num_players, hands=initial_hands)
        round_state = env._require_round()
        if round_state.starting_player != public_history.starting_player:
            raise ValueError("The starting seat must hold cloud 3 in the initial deal")

        for move in public_history.moves:
            if round_state.current_player != move.seat:
                raise ValueError(f"Seat {move.seat} cannot act at this point in the public history")
            env._play(round_state, move.kind, move.tiles)
        return env

    def clone(self) -> Self:
        """Copy the round so either environment can continue independently."""
        other = copy(self)
        other._round = self._require_round().clone()
        other._moves = self._moves.copy()
        return other

    def legal_actions(self) -> tuple[Action, ...]:
        """Return singles in ascending rank order, followed by pass when legal."""
        round_state = self._require_round()
        seat = round_state.current_player
        if seat is None:
            return ()
        remaining = len(round_state.hand(seat))
        return tuple(_encode_action(tile, remaining) for tile in round_state.legal_plays())

    def step(self, action: Action) -> StepResult:
        """Play a legal action and return the next seat's observation."""
        round_state = self._require_round()
        self._play(round_state, action.kind, action.tiles)

        seat = round_state.current_player
        if seat is None:
            scores = round_state.scores()
            rewards = tuple(score / round_state.score_scale for score in scores)
            return StepResult(None, True, scores, rewards)
        observation = self._observation(round_state, seat)
        return StepResult(observation, False, None, (0.0,) * round_state.num_players)

    def _play(self, round_state: Round, kind: ActionKind, tiles: tuple[int, ...]) -> None:
        seat = round_state.current_player
        if seat is None:
            raise RuntimeError("The round has ended")

        if kind == ActionKind.PASS and not tiles:
            round_state.play(None)
            self._moves.append(PublicMove(seat, ActionKind.PASS, ()))
        elif kind == ActionKind.SINGLE and len(tiles) == 1:
            tile = as_tile_id(tiles[0])
            round_state.play(tile)
            self._moves.append(PublicMove(seat, ActionKind.SINGLE, (tile,)))
        else:
            raise ValueError("Expected a single or pass action")

    def _require_round(self) -> Round:
        if self._round is None:
            raise RuntimeError("Call reset before playing a round")
        return self._round

    @staticmethod
    def _observation(round_state: Round, seat: int) -> Observation:
        return Observation(seat, _indicator(TILE_COUNT, round_state.hand(seat)))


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
