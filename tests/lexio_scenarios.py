from collections.abc import Sequence
from itertools import islice

import numpy as np
from numpy.typing import NDArray

from lexio_rl import ActionKind, LexioEnv, PublicHistory, PublicMove


def tile_id(number: int, suit: int = 0) -> int:
    return (number - 1) * 4 + suit


def tile_ids(mask: NDArray[np.int8]) -> tuple[int, ...]:
    return tuple(int(tile) for tile in np.flatnonzero(mask))


def scenario(
    hands: Sequence[Sequence[int]],
    *,
    starting_player: int = 0,
    earlier_moves: Sequence[PublicMove] = (),
    floor: PublicMove | None = None,
    passes: Sequence[int] = (),
    leading: bool | None = None,
) -> LexioEnv:
    """Build a round from remaining hands, the last play, and passes after it."""
    moves = list(earlier_moves)
    if floor is not None:
        moves.append(floor)
    moves.extend(PublicMove(seat, ActionKind.PASS, ()) for seat in passes)

    env = LexioEnv.from_sample(PublicHistory(len(hands), starting_player, tuple(moves)), hands)
    if leading is not None:
        can_pass = any(action.kind == ActionKind.PASS for action in env.legal_actions())
        if env.current_player is None or leading == can_pass:
            raise ValueError("The replayed turn does not match the requested lead status")
    return env


def leading_scenario(hand: tuple[int, ...], opponent: tuple[int, ...] = ()) -> LexioEnv:
    """Reach an exact seat-0 hand by legally discarding its other initial singles."""
    reserved = (tuple(sorted({tile_id(3), *hand})), opponent, ())
    used = {tile for tiles in reserved for tile in tiles}
    available = iter(tile for tile in range(36) if tile not in used)
    initial = tuple((*tiles, *islice(available, 12 - len(tiles))) for tiles in reserved)
    moves = tuple(
        move for tile in initial[0] if tile not in hand
        for move in (
            PublicMove(0, ActionKind.SINGLE, (tile,)),
            PublicMove(1, ActionKind.PASS, ()),
            PublicMove(2, ActionKind.PASS, ()),
        )
    )
    return scenario((hand, initial[1], initial[2]), earlier_moves=moves, leading=True)


def following_single_scenario(hand: tuple[int, ...], floor_tile: int) -> LexioEnv:
    """Reach an exact seat-0 hand facing a higher single after seat 2 passes."""
    bait = tile_id(3)
    env = leading_scenario((*hand, bait), (floor_tile,))
    for tiles in ((bait,), (floor_tile,), ()):
        env.step(next(action for action in env.legal_actions() if action.tiles == tiles))
    return scenario(
        env.true_hands(), starting_player=0, earlier_moves=env.public_history().moves, leading=False
    )


def following_combination_scenario(kind, floor, response) -> LexioEnv:
    reserved = (tuple(sorted({tile_id(3), *floor})), tuple(response), ())
    used = {tile for tiles in reserved for tile in tiles}
    available = iter(tile for tile in range(36) if tile not in used)
    lead, *others = tuple((*tiles, *islice(available, 12 - len(tiles))) for tiles in reserved)
    return scenario(
        (tuple(tile for tile in lead if tile not in floor), *others),
        floor=PublicMove(0, kind, tuple(sorted(floor))), leading=False,
    )
