import random
from dataclasses import replace
from itertools import islice

import numpy as np
import pytest
from numpy.typing import NDArray

from lexio_rl import Action, ActionKind, LexioEnv


def tile_id(number: int, suit: int = 0) -> int:
    return (number - 1) * 4 + suit


def tile_ids(mask: NDArray[np.int8]) -> tuple[int, ...]:
    return tuple(int(tile) for tile in np.flatnonzero(mask))


def deal_by_suit() -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(tile_id(number, suit) for number in range(1, 10))
        + tuple(tile_id(number, 3) for number in range(3 * suit + 1, 3 * suit + 4))
        for suit in range(3)
    )


def action_for(env: LexioEnv, tile: int | None = None) -> Action:
    tiles = () if tile is None else (tile,)
    return next(action for action in env.legal_actions() if action.tiles == tiles)


@pytest.mark.parametrize(
    ("players", "max_number", "hand_size"), [(3, 9, 12), (4, 13, 13), (5, 15, 12)]
)
def test_seeded_deal_uses_the_player_count_deck_and_starts_at_cloud_three(
    players: int, max_number: int, hand_size: int
) -> None:
    env = LexioEnv()
    random_state = random.getstate()
    first = env.reset(players, seed=1729)
    assert random.getstate() == random_state
    assert env.current_player == first.seat
    assert first.hand.shape == (60,)
    assert tile_id(3) in tile_ids(first.hand)

    hands = [tile_ids(first.hand)]
    for _ in range(players - 1):
        result = env.step(env.legal_actions()[0])
        assert result.observation is not None
        hands.append(tile_ids(result.observation.hand))

    assert [len(hand) for hand in hands] == [hand_size] * players
    assert sorted(tile for hand in hands for tile in hand) == list(range(4 * max_number))

    replay = env.reset(players, seed=1729)
    assert replay.seat == first.seat
    assert tile_ids(replay.hand) == hands[0]
    for hand in hands[1:]:
        result = env.step(env.legal_actions()[0])
        assert result.observation is not None
        assert tile_ids(result.observation.hand) == hand


def test_singles_follow_rank_and_a_seat_can_play_after_passing() -> None:
    env = LexioEnv()
    hands = deal_by_suit()
    first = env.reset(3, hands=hands)
    assert first.seat == 0
    assert tile_ids(first.hand) == tuple(sorted(hands[0]))
    assert [action.tiles[0] for action in env.legal_actions()] == [
        tile_id(3),
        tile_id(3, 3),
        *(tile_id(number) for number in range(4, 10)),
        tile_id(1),
        tile_id(1, 3),
        tile_id(2),
        tile_id(2, 3),
    ]

    wrong_hand = action_for(env, tile_id(9))
    env.step(action_for(env, tile_id(4)))
    with pytest.raises(ValueError):
        env.step(wrong_hand)
    lower_star = action_for(env, tile_id(4, 1))
    env.step(action_for(env))
    env.step(action_for(env, tile_id(4, 2)))
    env.step(action_for(env))
    assert env.current_player == 1
    with pytest.raises(ValueError):
        env.step(lower_star)
    assert env.current_player == 1
    env.step(action_for(env, tile_id(4, 3)))

    env.step(action_for(env))
    last_pass = action_for(env)
    result = env.step(last_pass)
    assert result.observation is not None
    assert result.observation.seat == env.current_player == 1
    assert tile_id(4, 3) not in tile_ids(result.observation.hand)
    assert env.legal_actions()[0].tiles == (tile_id(3, 1),)
    assert all(action.kind == ActionKind.SINGLE for action in env.legal_actions())
    with pytest.raises(ValueError):
        env.step(last_pass)


def test_round_stops_on_the_last_tile_and_settles_by_seat() -> None:
    env = LexioEnv()
    env.reset(3, hands=deal_by_suit())

    def play_before_finish(tile: int | None = None) -> None:
        result = env.step(action_for(env, tile))
        assert not result.done
        assert result.observation is not None
        assert result.scores is None
        assert result.rewards == (0.0, 0.0, 0.0)

    for number in (3, 4, 5, 6, 7):
        for suit in (0, 1, 2):
            play_before_finish(tile_id(number, suit))

    for number in (8, 9, 1):
        play_before_finish(tile_id(number))
        play_before_finish(tile_id(number, 1))
        play_before_finish()

    for tile in (tile_id(2), tile_id(1, 3), tile_id(2, 3)):
        play_before_finish(tile)
        play_before_finish()
        play_before_finish()

    last = action_for(env, tile_id(3, 3))
    result = env.step(last)
    assert result.done
    assert result.observation is None
    # The two players who still have tiles each hold one tile numbered 2.
    assert result.scores == (22, -2, -20)
    assert result.rewards == pytest.approx((22 / 384, -2 / 384, -20 / 384))
    assert env.current_player is None
    assert env.legal_actions() == ()
    with pytest.raises(RuntimeError):
        env.step(last)


@pytest.mark.parametrize(
    ("held_twos", "scores"),
    [(0, (24, -12, -12)), (2, (60, -84, 24)), (4, (204, -372, 168))],
)
def test_each_remaining_two_doubles_the_entire_hand_for_settlement(
    held_twos: int, scores: tuple[int, ...]
) -> None:
    twos = tuple(tile_id(2, suit) for suit in range(4))
    cloud_three = tile_id(3)
    other_tiles = iter(tile for tile in range(36) if tile not in (cloud_three, *twos))
    winner_tiles = (cloud_three, *twos[held_twos:])
    hands = (
        (*winner_tiles, *islice(other_tiles, 12 - len(winner_tiles))),
        (*twos[:held_twos], *islice(other_tiles, 12 - held_twos)),
        tuple(other_tiles),
    )
    env = LexioEnv()
    env.reset(3, hands=hands)
    for _ in range(11):
        env.step(env.legal_actions()[0])
        env.step(action_for(env))
        env.step(action_for(env))

    result = env.step(env.legal_actions()[0])
    assert result.done
    assert result.scores == scores
    assert result.rewards == pytest.approx(tuple(score / 384 for score in scores))


def test_single_and_pass_features_use_the_fixed_encoding() -> None:
    env = LexioEnv()
    env.reset(3, hands=deal_by_suit())

    single = action_for(env, tile_id(1, 3))
    assert single.rank_key == (13, 3)
    assert single.features.tiles.shape == (60,)
    assert tile_ids(single.features.tiles) == (tile_id(1, 3),)
    assert single.features.kind.shape == (9,)
    assert tile_ids(single.features.kind) == (0,)
    assert single.features.representative_number.shape == (15,)
    assert tile_ids(single.features.representative_number) == (13,)
    assert single.features.remaining_count == 11

    env.step(single)
    passed = action_for(env)
    assert passed.rank_key == ()
    assert passed.features.tiles.shape == (60,)
    assert tile_ids(passed.features.tiles) == ()
    assert passed.features.kind.shape == (9,)
    assert tile_ids(passed.features.kind) == (8,)
    assert passed.features.representative_number.shape == (15,)
    assert tile_ids(passed.features.representative_number) == ()
    assert passed.features.remaining_count == 12


def test_rank_metadata_does_not_change_which_action_is_played() -> None:
    env = LexioEnv()
    env.reset(3, hands=deal_by_suit())
    single = action_for(env, tile_id(4))
    action_with_changed_rank = replace(single, rank_key=(999,))

    assert action_with_changed_rank in env.legal_actions()
    result = env.step(action_with_changed_rank)
    assert result.observation is not None
    assert result.observation.seat == 1


def test_a_duplicate_tile_in_a_deal_is_rejected() -> None:
    cloud, star, moon = deal_by_suit()
    env = LexioEnv()
    env.reset(3, hands=(star, moon, cloud))
    assert env.current_player == 2

    with pytest.raises(ValueError, match="exactly once"):
        env.reset(3, hands=(star, moon, (*cloud[:-1], star[0])))
    assert env.current_player == 2
    assert action_for(env, cloud[-1]).tiles == (cloud[-1],)


@pytest.mark.parametrize("seed", range(10))
def test_seeded_random_singles_end_a_three_player_round(seed: int) -> None:
    env = LexioEnv()
    env.reset(3, seed=seed)
    choices = random.Random(seed)

    # Each played tile permits at most two passes before another tile is played.
    for _ in range(36 * 3):
        result = env.step(choices.choice(env.legal_actions()))
        if result.done:
            assert result.scores is not None
            assert sum(result.scores) == 0
            assert all(-1 <= reward <= 1 for reward in result.rewards)
            break
    else:
        pytest.fail("The singles round did not finish within 108 turns")
