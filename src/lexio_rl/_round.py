from copy import copy
from typing import Self

from ._combinations import ActionKind, Combination, combinations_for_hand
from ._tiles import CLOUD_THREE, MAX_NUMBERS, TWO_TILES

MAX_SETTLEMENT_MULTIPLIER = 2 ** len(TWO_TILES)
COMBINATION_SIZES = (1, 2, 3, 5)


class Round:
    def __init__(self, hands: tuple[set[int], ...]) -> None:
        self._hands = hands
        self.num_players = len(hands)
        self._max_number = MAX_NUMBERS[self.num_players]
        self.score_scale = MAX_SETTLEMENT_MULTIPLIER * (self.num_players - 1) * len(hands[0])
        self.starting_player = next(
            seat for seat, hand in enumerate(hands) if CLOUD_THREE in hand
        )
        self.current_player: int | None = self.starting_player
        self.floor: Combination | None = None
        self.consecutive_passes = 0

    def clone(self) -> Self:
        other = copy(self)
        other._hands = tuple(hand.copy() for hand in self._hands)
        return other

    def hand(self, seat: int) -> tuple[int, ...]:
        """Return a read-only snapshot of a seat's hand."""
        return tuple(self._hands[seat])

    def hand_size(self, seat: int) -> int:
        return len(self._hands[seat])

    def legal_plays(self) -> tuple[Combination | None, ...]:
        if self.current_player is None:
            return ()

        hand = self._hands[self.current_player]
        sizes = COMBINATION_SIZES if self.floor is None else (len(self.floor.tiles),)
        candidates = combinations_for_hand(hand, sizes, self._max_number)
        plays = tuple(
            sorted(
                (play for play in candidates if self._beats_floor(play)),
                key=lambda play: (len(play.tiles), play.rank_key, play.tiles),
            )
        )
        if self.floor is not None:
            return (*plays, None)
        return plays

    def play(self, kind: ActionKind, tiles: tuple[int, ...]) -> None:
        seat = self.current_player
        if seat is None:
            raise RuntimeError("The round has ended")

        hand = self._hands[seat]
        if kind == ActionKind.PASS and not tiles:
            if self.floor is None:
                raise ValueError("The lead player cannot pass")
            self.consecutive_passes += 1
            if self.consecutive_passes == self.num_players - 1:
                self.floor = None
                self.consecutive_passes = 0
        else:
            if len(set(tiles)) != len(tiles) or not hand.issuperset(tiles):
                raise ValueError("A combination must use distinct tiles from the current hand")
            candidates = combinations_for_hand(tiles, (len(tiles),), self._max_number)
            play = next(
                (candidate for candidate in candidates if candidate.tiles == tiles and candidate.kind == kind),
                None,
            )
            if play is None or not self._beats_floor(play):
                raise ValueError("The combination is not legal on the current floor")
            hand.difference_update(tiles)
            self.floor = play
            self.consecutive_passes = 0
            if not hand:
                self.current_player = None
                return

        self.current_player = (seat + 1) % self.num_players

    def scores(self) -> tuple[int, ...]:
        weighted_counts = tuple(len(hand) * 2 ** len(hand & TWO_TILES) for hand in self._hands)
        total = sum(weighted_counts)
        return tuple(total - self.num_players * count for count in weighted_counts)

    def _beats_floor(self, play: Combination) -> bool:
        return self.floor is None or (
            len(play.tiles) == len(self.floor.tiles) and play.rank_key > self.floor.rank_key
        )
