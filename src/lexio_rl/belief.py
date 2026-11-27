"""Belief computations that need no learning (docs/spec/03-belief.md 2·3·8절, Spec 5-2 #42).

Everything here is computed from the acting seat's ``Observation`` and the round's
``PublicHistory`` only, except the functions that take ``true_hands`` explicitly
(Oracle input and supervision targets). Opponent slots follow the observation:
slot ``j`` is the ``j``-th seat after the acting seat; missing seats are zero (D-08).
numpy only, so the CI install without PyTorch can test it.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ._combinations import ActionKind, Combination, combinations_for_hand
from ._tiles import MAX_NUMBERS, NUMBER_COUNT, SUIT_COUNT, TILE_COUNT
from .environment import MAX_OPPONENTS, MIN_PLAYERS, Observation, PublicHistory

COMBINATION_SIZES = (1, 2, 3, 5)
FIVE_TILE_KINDS = (
    ActionKind.STRAIGHT, ActionKind.FLUSH, ActionKind.FULL_HOUSE,
    ActionKind.FOUR_OF_A_KIND, ActionKind.STRAIGHT_FLUSH,
)
# Pass-record ordinal scales (D-98): 1-3 tiles use the representative number rank 1..15;
# five tiles use (kind order, number rank) in lexicographic order, 1..75.
SMALL_ORDINAL_MAX = NUMBER_COUNT
FIVE_ORDINAL_MAX = len(FIVE_TILE_KINDS) * NUMBER_COUNT

ONE_TILES = tuple(range(0, SUIT_COUNT))
TWO_TILES = tuple(range(SUIT_COUNT, 2 * SUIT_COUNT))

B1_SECTIONS = (
    ("unseen", TILE_COUNT),
    ("unseen_per_number", NUMBER_COUNT),
    ("opponent_remaining", MAX_OPPONENTS),
    ("pass_record", MAX_OPPONENTS * len(COMBINATION_SIZES)),
    ("unseen_beats_floor", len(COMBINATION_SIZES)),
    ("unseen_two_one", 2),
)
B1_DIM = sum(size for _, size in B1_SECTIONS)
ORACLE_DIM = MAX_OPPONENTS * TILE_COUNT


def num_players(observation: Observation) -> int:
    return MIN_PLAYERS + int(np.flatnonzero(observation.num_players_one_hot)[0])


def opponent_count(observation: Observation) -> int:
    return num_players(observation) - 1


def unseen_tiles(observation: Observation) -> NDArray[np.int8]:
    """U = tiles this player count uses - my hand - every played tile (60 x 0/1)."""
    unseen = np.zeros(TILE_COUNT, dtype=np.int8)
    unseen[: MAX_NUMBERS[num_players(observation)] * SUIT_COUNT] = 1
    unseen[observation.hand.astype(bool)] = 0
    unseen[observation.played_tiles.astype(bool)] = 0
    return unseen


def _combination(kind: ActionKind, tiles: Sequence[int], max_number: int) -> Combination:
    tiles = tuple(tiles)
    for candidate in combinations_for_hand(tiles, (len(tiles),), max_number):
        if candidate.tiles == tiles and candidate.kind == kind:
            return candidate
    raise ValueError(f"Not a {kind.name} combination: {tiles}")


def combination_ordinal(combination: Combination) -> float:
    """Scaled rank of a floor combination for the pass record, in (0, 1]."""
    rank = combination.ranks[0] + 1
    if len(combination.tiles) == 5:
        return (FIVE_TILE_KINDS.index(combination.kind) * NUMBER_COUNT + rank) / FIVE_ORDINAL_MAX
    return rank / SMALL_ORDINAL_MAX


def pass_record(observation: Observation, history: PublicHistory) -> NDArray[np.float32]:
    """Per opponent slot and size 1/2/3/5: the lowest floor that opponent passed on, else 0."""
    players = num_players(observation)
    if history.num_players != players:
        raise ValueError("The public history is from a round with a different player count")
    max_number = MAX_NUMBERS[players]
    record = np.zeros((MAX_OPPONENTS, len(COMBINATION_SIZES)), dtype=np.float32)
    floor: Combination | None = None
    passes = 0
    for move in history.moves:
        if move.kind == ActionKind.PASS:
            if floor is None:
                raise ValueError("The public history has a pass without a floor")
            slot = (move.seat - observation.seat) % players - 1
            if slot >= 0:
                column = COMBINATION_SIZES.index(len(floor.tiles))
                value = np.float32(combination_ordinal(floor))
                if record[slot, column] == 0 or value < record[slot, column]:
                    record[slot, column] = value
            passes += 1
            if passes == players - 1:
                floor, passes = None, 0
        else:
            floor, passes = _combination(move.kind, move.tiles, max_number), 0
    return record


def floor_combination(observation: Observation) -> Combination | None:
    if observation.is_leading:
        return None
    tiles = tuple(int(tile) for tile in np.flatnonzero(observation.floor_tiles))
    kind = ActionKind(int(np.flatnonzero(observation.floor_kind)[0]))
    return _combination(kind, tiles, MAX_NUMBERS[num_players(observation)])


def unseen_beats_floor(observation: Observation, unseen: NDArray[np.int8] | None = None) -> NDArray[np.float32]:
    """1 in the floor's size cell if some combination of U beats the floor; all 0 when leading."""
    beats = np.zeros(len(COMBINATION_SIZES), dtype=np.float32)
    floor = floor_combination(observation)
    if floor is None:
        return beats
    size = len(floor.tiles)
    unseen = unseen_tiles(observation) if unseen is None else unseen
    tiles = tuple(int(tile) for tile in np.flatnonzero(unseen))
    candidates = combinations_for_hand(tiles, (size,), MAX_NUMBERS[num_players(observation)])
    # Same comparison as the rule engine: equal size, larger rank key (01 문서).
    beats[COMBINATION_SIZES.index(size)] = float(any(c.rank_key > floor.rank_key for c in candidates))
    return beats


def b1_features(observation: Observation, history: PublicHistory) -> NDArray[np.float32]:
    """The 101-dimensional B1 rule feature vector (03 문서 3절, D-98)."""
    unseen = unseen_tiles(observation)
    per_number = unseen.reshape(NUMBER_COUNT, SUIT_COUNT).sum(axis=1)
    features = np.concatenate((
        unseen,
        per_number,
        observation.opponent_remaining_counts,
        pass_record(observation, history).reshape(-1),
        unseen_beats_floor(observation, unseen),
        np.asarray([unseen[list(TWO_TILES)].sum(), unseen[list(ONE_TILES)].sum()]),
    )).astype(np.float32)
    assert features.size == B1_DIM
    return features


def baseline_owner_probabilities(observation: Observation) -> NDArray[np.float64]:
    """B1 baseline p(x_u = j) = n_j / |U| for u in U; zero elsewhere (accuracy reference only)."""
    unseen = unseen_tiles(observation).astype(bool)
    remaining = observation.opponent_remaining_counts.astype(np.float64)
    probabilities = np.zeros((TILE_COUNT, MAX_OPPONENTS))
    total = unseen.sum()
    if total:
        probabilities[unseen] = remaining / total
    return probabilities


def _opponent_hands(observation: Observation, true_hands: Sequence[Sequence[int]]) -> list[Sequence[int]]:
    players = num_players(observation)
    if len(true_hands) != players:
        raise ValueError("Expected one true hand per seat")
    return [true_hands[(observation.seat + slot + 1) % players] for slot in range(players - 1)]


def oracle_features(observation: Observation, true_hands: Sequence[Sequence[int]]) -> NDArray[np.float32]:
    """Actual opponent hands, 60 x 0/1 per opponent slot (240, missing slots zero; D-17)."""
    slots = np.zeros((MAX_OPPONENTS, TILE_COUNT), dtype=np.float32)
    for slot, hand in enumerate(_opponent_hands(observation, true_hands)):
        slots[slot, list(hand)] = 1
    return slots.reshape(-1)


def true_owners(observation: Observation, true_hands: Sequence[Sequence[int]]) -> NDArray[np.int64]:
    """Opponent slot owning each tile of U, -1 for tiles outside U (supervision target)."""
    owners = np.full(TILE_COUNT, -1, dtype=np.int64)
    for slot, hand in enumerate(_opponent_hands(observation, true_hands)):
        owners[list(hand)] = slot
    if not np.array_equal(owners >= 0, unseen_tiles(observation).astype(bool)):
        raise ValueError("The true hands do not match the observation")
    return owners


def tile_log_likelihood(log_probabilities: NDArray[np.floating], owners: NDArray[np.int64]) -> float:
    """Mean over u in U of log p(x_u = actual owner), from 60 x 4 log-probabilities."""
    unseen = owners >= 0
    return float(np.asarray(log_probabilities, dtype=np.float64)[unseen, owners[unseen]].mean())


def belief_accuracy(
    probabilities: NDArray[np.floating], observation: Observation, true_hands: Sequence[Sequence[int]],
) -> tuple[float, float]:
    """(tile log-likelihood, count error) of owner probabilities (60 x 4, tile-major) (03 문서 8절).

    Log-likelihood is the mean over u in U of log p(x_u = actual owner). Count error is
    (1 / (N-1)) * sum_j sum_k |c_hat_jk - c*_jk| with c_hat_jk the probability mass of
    number k on slot j and c*_jk the actual count.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (TILE_COUNT, MAX_OPPONENTS):
        raise ValueError("Expected 60 x 4 owner probabilities")
    owners = true_owners(observation, true_hands)
    unseen = owners >= 0
    with np.errstate(divide="ignore"):
        log_likelihood = float(np.log(probabilities[unseen, owners[unseen]]).mean())
    opponents = opponent_count(observation)
    actual = np.zeros((MAX_OPPONENTS, NUMBER_COUNT))
    for slot in range(opponents):
        actual[slot] = (owners == slot).reshape(NUMBER_COUNT, SUIT_COUNT).sum(axis=1)
    masked = np.where(unseen[:, None], probabilities, 0.0)
    expected = masked.reshape(NUMBER_COUNT, SUIT_COUNT, MAX_OPPONENTS).sum(axis=1).T
    error = float(np.abs(expected[:opponents] - actual[:opponents]).sum() / opponents)
    return log_likelihood, error
