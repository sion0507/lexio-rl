from copy import copy
from typing import Self

from ._tiles import CLOUD_THREE, TWO_TILES, single_rank

MAX_SETTLEMENT_MULTIPLIER = 2 ** len(TWO_TILES)


class Round:
    def __init__(self, hands: tuple[set[int], ...]) -> None:
        self._hands = hands
        self.num_players = len(hands)
        self.score_scale = MAX_SETTLEMENT_MULTIPLIER * (self.num_players - 1) * len(hands[0])
        self.starting_player = next(
            seat for seat, hand in enumerate(hands) if CLOUD_THREE in hand
        )
        self.current_player: int | None = self.starting_player
        self.floor: int | None = None
        self.consecutive_passes = 0

    def clone(self) -> Self:
        other = copy(self)
        other._hands = tuple(hand.copy() for hand in self._hands)
        return other

    def hand(self, seat: int) -> tuple[int, ...]:
        """Return a read-only snapshot of a seat's hand."""
        return tuple(self._hands[seat])

    def legal_plays(self) -> tuple[int | None, ...]:
        if self.current_player is None:
            return ()

        hand = self._hands[self.current_player]
        plays = tuple(
            sorted((tile for tile in hand if self._beats_floor(tile)), key=single_rank)
        )
        if self.floor is not None:
            return (*plays, None)
        return plays

    def play(self, tile: int | None) -> None:
        seat = self.current_player
        if seat is None:
            raise RuntimeError("The round has ended")

        hand = self._hands[seat]
        if tile is None:
            if self.floor is None:
                raise ValueError("The lead player cannot pass")
            self.consecutive_passes += 1
            if self.consecutive_passes == self.num_players - 1:
                self.floor = None
                self.consecutive_passes = 0
        else:
            if tile not in hand or not self._beats_floor(tile):
                raise ValueError("The tile is not a legal single")
            hand.remove(tile)
            self.floor = tile
            self.consecutive_passes = 0
            if not hand:
                self.current_player = None
                return

        self.current_player = (seat + 1) % self.num_players

    def scores(self) -> tuple[int, ...]:
        weighted_counts = tuple(len(hand) * 2 ** len(hand & TWO_TILES) for hand in self._hands)
        total = sum(weighted_counts)
        return tuple(total - self.num_players * count for count in weighted_counts)

    def _beats_floor(self, tile: int) -> bool:
        return self.floor is None or single_rank(tile) > single_rank(self.floor)
