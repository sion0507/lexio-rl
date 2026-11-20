from collections import defaultdict
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from enum import IntEnum
from functools import cache
from itertools import combinations, product

from ._tiles import SUIT_COUNT, single_rank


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


@dataclass(frozen=True, slots=True)
class Combination:
    tiles: tuple[int, ...]
    kind: ActionKind
    ranks: tuple[int, ...]

    @property
    def rank_key(self) -> tuple[int, ...]:
        if len(self.tiles) == 5:
            return (self.kind.value, *self.ranks)
        return self.ranks

    @property
    def representative_number_index(self) -> int:
        return self.ranks[0]


def combinations_for_hand(
    hand: Collection[int], sizes: tuple[int, ...], max_number: int
) -> Iterator[Combination]:
    sorted_hand = sorted(hand)
    by_number: dict[int, list[int]] = defaultdict(list)
    for tile in sorted_hand:
        if 1 in sizes:
            yield Combination((tile,), ActionKind.SINGLE, single_rank(tile))
        by_number[tile // SUIT_COUNT + 1].append(tile)

    for tiles in by_number.values():
        number_rank = single_rank(tiles[0])[0]
        if 2 in sizes:
            for pair in combinations(tiles, 2):
                yield Combination(pair, ActionKind.PAIR, (number_rank, single_rank(pair[-1])[1]))
        if 3 in sizes:
            for triple in combinations(tiles, 3):
                yield Combination(triple, ActionKind.TRIPLE, (number_rank,))

    if 5 in sizes and len(sorted_hand) >= 5:
        yield from _straights_and_flushes(sorted_hand, by_number, max_number)
        yield from _full_houses_and_fours(sorted_hand, by_number)


@cache
def _straight_sequences(max_number: int) -> frozenset[tuple[int, ...]]:
    return frozenset((
        (1, 2, 3, 4, 5),
        (2, 3, 4, 5, 6),
        (1, *range(max_number - 3, max_number + 1)),
        *(tuple(range(start, start + 5)) for start in range(3, max_number - 3)),
    ))


def _straights_and_flushes(
    hand: list[int], by_number: dict[int, list[int]], max_number: int
) -> Iterator[Combination]:
    straight_sequences = _straight_sequences(max_number)
    for numbers in straight_sequences:
        for tiles in product(*(by_number.get(number, ()) for number in numbers)):
            suits = {tile % SUIT_COUNT for tile in tiles}
            kind = ActionKind.STRAIGHT_FLUSH if len(suits) == 1 else ActionKind.STRAIGHT
            yield Combination(tiles, kind, _five_distinct_number_ranks(tiles))

    by_suit: dict[int, list[int]] = defaultdict(list)
    for tile in hand:
        by_suit[tile % SUIT_COUNT].append(tile)
    for suited_tiles in by_suit.values():
        for tiles in combinations(suited_tiles, 5):
            numbers = tuple(tile // SUIT_COUNT + 1 for tile in tiles)
            if numbers not in straight_sequences:
                yield Combination(tiles, ActionKind.FLUSH, _five_distinct_number_ranks(tiles))


def _five_distinct_number_ranks(tiles: tuple[int, ...]) -> tuple[int, ...]:
    highest, *others = sorted(map(single_rank, tiles), reverse=True)
    return (highest[0], *(number for number, _ in others), highest[1])


def _full_houses_and_fours(
    hand: list[int], by_number: dict[int, list[int]]
) -> Iterator[Combination]:
    pairs = [
        (number, pair)
        for number, tiles in by_number.items()
        for pair in combinations(tiles, 2)
    ]
    for number, tiles in by_number.items():
        rank = (single_rank(tiles[0])[0],)
        for triple in combinations(tiles, 3):
            for pair_number, pair in pairs:
                if pair_number != number:
                    yield Combination(tuple(sorted((*triple, *pair))), ActionKind.FULL_HOUSE, rank)
        if len(tiles) == SUIT_COUNT:
            for kicker in hand:
                if kicker not in tiles:
                    yield Combination(
                        tuple(sorted((*tiles, kicker))), ActionKind.FOUR_OF_A_KIND, rank
                    )
