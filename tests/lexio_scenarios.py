from collections.abc import Sequence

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
