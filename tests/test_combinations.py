from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from itertools import islice

import pytest

from lexio_rl import ActionKind, LexioEnv, PublicMove
from lexio_scenarios import scenario, tile_id, tile_ids


def _complete_deal(
    players: int, reserved_hands: Sequence[tuple[int, ...]]
) -> tuple[tuple[int, ...], ...]:
    deck_size = {3: 36, 4: 52, 5: 60}[players]
    reserved = {tile for hand in reserved_hands for tile in hand}
    available = iter(tile for tile in range(deck_size) if tile not in reserved)
    partial_hands = (*reserved_hands, *((),) * (players - len(reserved_hands)))
    return tuple(
        (*hand, *islice(available, deck_size // players - len(hand))) for hand in partial_hands
    )


def _with_floor(
    kind: ActionKind, floor: tuple[int, ...], response: tuple[int, ...], players: int = 3
) -> LexioEnv:
    opening = tuple(sorted({tile_id(3), *floor}))
    lead, *others = _complete_deal(players, (opening, response))
    return scenario(
        (tuple(tile for tile in lead if tile not in floor), *others),
        floor=PublicMove(0, kind, tuple(sorted(floor))),
        leading=False,
    )


def _with_lead(hand: tuple[int, ...], players: int = 3) -> LexioEnv:
    lead, *others = _complete_deal(players, (tuple(sorted({tile_id(3), *hand})),))
    moves = tuple(
        move
        for tile in lead
        if tile not in hand
        for move in (
            PublicMove(0, ActionKind.SINGLE, (tile,)),
            *(PublicMove(seat, ActionKind.PASS, ()) for seat in range(1, players)),
        )
    )
    return scenario((hand, *others), earlier_moves=moves, leading=True)


def _tiles(numbers: Sequence[int], suits: int | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(suits, int):
        suits = (suits,) * len(numbers)
    return tuple(sorted(tile_id(number, suit) for number, suit in zip(numbers, suits, strict=True)))


@pytest.mark.parametrize(
    ("kind", "floor", "higher", "lower"),
    [
        (ActionKind.PAIR, (12, 13), (14, 15), (9, 10)),  # same number, Sun beats Star
        (ActionKind.PAIR, (0, 3), (4, 5), (32, 35)),  # 2 beats 1, 9 loses to 1
        (ActionKind.TRIPLE, (0, 1, 2), (4, 5, 6), (32, 33, 34)),
    ],
)
def test_pair_and_triple_responses_have_the_same_size_and_higher_rank(
    kind: ActionKind, floor: tuple[int, ...], higher: tuple[int, ...], lower: tuple[int, ...]
) -> None:
    env = _with_floor(kind, floor, (*higher, *lower))

    actions = env.legal_actions()
    assert all(action.kind in (kind, ActionKind.PASS) for action in actions)
    by_tiles = {action.tiles: action for action in actions}
    assert lower not in by_tiles
    assert () in by_tiles
    chosen = by_tiles[higher]
    before = env.true_hands()
    with pytest.raises(ValueError):
        env.step(replace(chosen, tiles=lower, rank_key=(999,)))
    assert env.true_hands() == before
    assert env.current_player == 1

    env.step(replace(chosen, rank_key=()))
    assert env.true_hands()[1] == tuple(tile for tile in before[1] if tile not in higher)
    assert env.public_history().moves[-1] == PublicMove(1, kind, higher)


@pytest.mark.parametrize(
    ("players", "numbers", "ordinary_starts", "wrapped"),
    [
        (3, tuple(range(1, 10)), (3, 4, 5), (1, 6, 7, 8, 9)),
        (4, tuple(range(1, 14)), (3, 4, 5, 6, 7, 8, 9), (1, 10, 11, 12, 13)),
        (5, (1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15), (3, 11), (1, 12, 13, 14, 15)),
    ],
)
def test_straights_follow_the_deck_specific_sequences_in_rank_order(
    players: int, numbers: tuple[int, ...], ordinary_starts: tuple[int, ...], wrapped: tuple[int, ...]
) -> None:
    hand = {number: tile_id(number, 0 if number == 3 else number % 4) for number in numbers}
    env = _with_lead(tuple(hand.values()), players)
    expected = [tuple(range(start, start + 5)) for start in ordinary_starts]
    expected.extend([wrapped, (2, 3, 4, 5, 6), (1, 2, 3, 4, 5)])
    straights = [action.tiles for action in env.legal_actions() if action.kind == ActionKind.STRAIGHT]
    assert straights == [tuple(hand[number] for number in straight) for straight in expected]


_THREE_PLAYER_STRAIGHTS = (
    (3, 4, 5, 6, 7),
    (4, 5, 6, 7, 8),
    (5, 6, 7, 8, 9),
    (1, 6, 7, 8, 9),
    (2, 3, 4, 5, 6),
    (1, 2, 3, 4, 5),
)


@pytest.mark.parametrize("floor_index", range(len(_THREE_PLAYER_STRAIGHTS)))
def test_only_higher_straights_can_follow_each_three_player_straight(floor_index: int) -> None:
    floor_numbers = _THREE_PLAYER_STRAIGHTS[floor_index]
    floor = _tiles(floor_numbers, tuple(2 + number % 2 for number in floor_numbers))
    response = {number: tile_id(number, number % 2) for number in range(1, 10)}
    env = _with_floor(ActionKind.STRAIGHT, floor, tuple(response.values()))

    # The responder's suits are lower, so a straight with equal numbers also loses.
    candidates = [
        tuple(response[number] for number in numbers)
        for numbers in _THREE_PLAYER_STRAIGHTS
    ]
    legal = {action.tiles for action in env.legal_actions() if action.kind == ActionKind.STRAIGHT}
    assert [tiles for tiles in candidates if tiles in legal] == candidates[floor_index + 1 :]


_FIVE_TILE_KINDS = [
    (ActionKind.STRAIGHT, _tiles((1, 2, 3, 4, 5), (0, 0, 1, 0, 1))),
    (ActionKind.FLUSH, _tiles((3, 4, 5, 7, 8), 2)),
    (ActionKind.FULL_HOUSE, _tiles((8, 8, 8, 9, 9), (0, 1, 3, 0, 2))),
    (ActionKind.FOUR_OF_A_KIND, _tiles((2, 2, 2, 2, 3), (0, 1, 2, 3, 2))),
    (ActionKind.STRAIGHT_FLUSH, _tiles((3, 4, 5, 6, 7), 3)),
]


@pytest.mark.parametrize(
    ("lower", "higher"),
    list(zip(_FIVE_TILE_KINDS, _FIVE_TILE_KINDS[1:])),
)
def test_five_tile_kind_precedes_number_rank(
    lower: tuple[ActionKind, tuple[int, ...]], higher: tuple[ActionKind, tuple[int, ...]]
) -> None:
    low_kind, low_tiles = lower
    high_kind, high_tiles = higher
    env = _with_floor(low_kind, low_tiles, high_tiles)
    responses = env.legal_actions()
    assert all(action.kind == ActionKind.PASS or len(action.tiles) == 5 for action in responses)
    assert (high_kind, high_tiles) in {(action.kind, action.tiles) for action in responses}
    env = _with_floor(high_kind, high_tiles, low_tiles)
    assert low_tiles not in {action.tiles for action in env.legal_actions()}


@pytest.mark.parametrize(
    ("kind", "lower", "higher"),
    [
        (
            ActionKind.STRAIGHT,
            _tiles((1, 2, 3, 4, 5), (3, 1, 1, 3, 3)),
            _tiles((1, 2, 3, 4, 5), (0, 2, 2, 0, 0)),
        ),
        (ActionKind.FLUSH, _tiles((1, 3, 4, 5, 8), 3), _tiles((1, 3, 4, 5, 9), 1)),
        (ActionKind.FLUSH, _tiles((1, 3, 4, 5, 8), 1), _tiles((1, 3, 4, 5, 8), 2)),
        (
            ActionKind.FULL_HOUSE,
            _tiles((9, 9, 9, 2, 2), (0, 1, 2, 0, 1)),
            _tiles((1, 1, 1, 4, 4), (0, 1, 2, 0, 1)),
        ),
        (
            ActionKind.FOUR_OF_A_KIND,
            _tiles((9, 9, 9, 9, 2), (0, 1, 2, 3, 0)),
            _tiles((1, 1, 1, 1, 3), (0, 1, 2, 3, 1)),
        ),
        (ActionKind.STRAIGHT_FLUSH, _tiles((6, 7, 8, 9, 1), 3), _tiles((2, 3, 4, 5, 6), 1)),
        (ActionKind.STRAIGHT_FLUSH, _tiles((6, 7, 8, 9, 1), 1), _tiles((6, 7, 8, 9, 1), 2)),
    ],
)
def test_five_tile_combinations_use_kind_specific_tiebreaks(
    kind: ActionKind, lower: tuple[int, ...], higher: tuple[int, ...]
) -> None:
    higher_actions = _with_floor(kind, lower, higher).legal_actions()
    assert (kind, higher) in {(action.kind, action.tiles) for action in higher_actions}
    lower_actions = _with_floor(kind, higher, lower).legal_actions()
    assert lower not in {action.tiles for action in lower_actions}


def test_small_hand_enumerates_each_combination_once() -> None:
    hand = (*_tiles(range(3, 9), 0), *(tile_id(3, suit) for suit in (1, 2, 3)), tile_id(4, 1))
    actions = _with_lead(hand).legal_actions()

    assert Counter(action.kind for action in actions) == {
        ActionKind.SINGLE: 10,
        ActionKind.PAIR: 7,
        ActionKind.TRIPLE: 4,
        ActionKind.STRAIGHT: 8,
        ActionKind.FLUSH: 4,
        ActionKind.FULL_HOUSE: 4,
        ActionKind.FOUR_OF_A_KIND: 6,
        ActionKind.STRAIGHT_FLUSH: 2,
    }
    assert len({action.tiles for action in actions}) == len(actions)
    assert all(action.tiles == tuple(sorted(action.tiles)) for action in actions)


@pytest.mark.parametrize(
    ("kind", "tiles", "representative_index"),
    [
        (ActionKind.PAIR, (4, 5), 14),
        (ActionKind.TRIPLE, (0, 1, 2), 13),
        *[(kind, tiles, rank) for (kind, tiles), rank in zip(_FIVE_TILE_KINDS, (14, 5, 5, 14, 4))],
    ],
)
def test_combination_features_and_final_play(
    kind: ActionKind, tiles: tuple[int, ...], representative_index: int
) -> None:
    env = _with_lead(tiles)
    chosen = next(action for action in env.legal_actions() if action.tiles == tiles)
    assert chosen.kind == kind
    assert tile_ids(chosen.features.tiles) == tiles
    assert tile_ids(chosen.features.kind) == (kind.value,)
    assert tile_ids(chosen.features.representative_number) == (representative_index,)
    assert chosen.features.remaining_count == 0

    clone = env.clone()
    result = clone.step(chosen)
    assert result.done
    assert result.scores is not None and sum(result.scores) == 0
    assert clone.legal_actions() == ()
    assert env.true_hands()[0] == tiles
    restored = LexioEnv.from_sample(clone.public_history(), clone.true_hands())
    assert restored.current_player is None
    assert restored.true_hands() == clone.true_hands()


@pytest.mark.parametrize(
    ("tiles", "expected_kinds"),
    [
        (_tiles((3, 4), 0), ()),
        (_tiles((3, 3, 4), (0, 1, 0)), ()),
        (_tiles((4, 4, 4, 4), (0, 1, 2, 3)), ()),
        (_tiles((7, 8, 9, 1, 2), (0, 1, 2, 3, 0)), ()),
        (_tiles((8, 9, 1, 2, 3), (0, 1, 2, 3, 0)), ()),
        (_tiles((3, 4, 5, 7, 8), (0, 0, 0, 0, 1)), ()),
        (_tiles((4, 4, 4, 5, 6), (0, 1, 2, 0, 0)), ()),
        (_tiles((7, 8, 9, 1, 2), 0), (ActionKind.FLUSH,)),
        (_tiles((3, 4, 5, 6, 7), (0, 0, 0, 0, 1)), (ActionKind.STRAIGHT,)),
    ],
)
def test_lead_offers_tile_sets_only_under_their_valid_kind(
    tiles: tuple[int, ...], expected_kinds: tuple[ActionKind, ...]
) -> None:
    env = _with_lead(tiles)
    assert tuple(action.kind for action in env.legal_actions() if action.tiles == tiles) == expected_kinds


def test_invalid_combinations_do_not_change_the_round() -> None:
    fours = _tiles((4, 4, 4, 4), (0, 1, 2, 3))
    kicker = tile_id(2)
    env = _with_lead((kicker, *fours))
    chosen = next(action for action in env.legal_actions() if action.kind == ActionKind.FOUR_OF_A_KIND)
    invalid_actions = (
        replace(chosen, tiles=fours),
        replace(chosen, tiles=(fours[0], fours[0]), kind=ActionKind.PAIR),
        replace(chosen, tiles=(kicker, fours[0]), kind=ActionKind.PAIR),
        replace(chosen, kind=ActionKind.FLUSH),
        replace(chosen, tiles=chosen.tiles[::-1]),
    )
    history, hands = env.public_history(), env.true_hands()
    for action in invalid_actions:
        with pytest.raises(ValueError):
            env.step(action)
        assert env.public_history() == history
        assert env.true_hands() == hands
        assert env.current_player == 0
