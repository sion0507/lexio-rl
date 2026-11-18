from collections.abc import Sequence
from operator import index
from random import Random
from typing import SupportsIndex

SUIT_COUNT = 4
NUMBER_COUNT = 15
TILE_COUNT = NUMBER_COUNT * SUIT_COUNT
TWO_TILES = frozenset(range(SUIT_COUNT, 2 * SUIT_COUNT))
CLOUD_THREE = (3 - 1) * SUIT_COUNT
MAX_NUMBERS = {3: 9, 4: 13, 5: 15}


def as_tile_id(tile: SupportsIndex) -> int:
    try:
        return index(tile)
    except TypeError as exc:
        raise ValueError("Tile IDs must be integers") from exc


def single_rank(tile: int) -> tuple[int, int]:
    number_index, suit = divmod(tile, SUIT_COUNT)
    return (number_index - 2) % NUMBER_COUNT, suit


def deal_hands(
    num_players: int, seed: int | None, hands: Sequence[Sequence[int]] | None
) -> tuple[set[int], ...]:
    if num_players not in MAX_NUMBERS:
        raise ValueError("num_players must be 3, 4, or 5")

    deck = list(range(MAX_NUMBERS[num_players] * SUIT_COUNT))
    hand_size = len(deck) // num_players
    if hands is None:
        Random(seed).shuffle(deck)
        return tuple(set(deck[start : start + hand_size]) for start in range(0, len(deck), hand_size))

    if seed is not None:
        raise ValueError("Specify either seed or hands")
    if len(hands) != num_players or any(len(hand) != hand_size for hand in hands):
        raise ValueError(f"Expected {num_players} hands of {hand_size} tiles each")

    tile_ids = [tuple(as_tile_id(tile) for tile in hand) for hand in hands]
    if sorted(tile for hand in tile_ids for tile in hand) != deck:
        raise ValueError("The hands must contain every tile in the deck exactly once")
    return tuple(set(hand) for hand in tile_ids)
