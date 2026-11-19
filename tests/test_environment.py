import random
from dataclasses import replace
from itertools import islice

import numpy as np
import pytest

from lexio_rl import Action, ActionKind, LexioEnv, PublicMove
from lexio_scenarios import scenario, tile_id, tile_ids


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
    ("players", "expected_num_players_one_hot", "remaining_counts", "opponent_mask"),
    [
        (3, (1, 0, 0), (12, 12, 0, 0), (1, 1, 0, 0)),
        (4, (0, 1, 0), (13, 13, 13, 0), (1, 1, 1, 0)),
        (5, (0, 0, 1), (12, 12, 12, 12), (1, 1, 1, 1)),
    ],
)
def test_reset_observation_has_fixed_shapes_and_marks_the_lead(
    players: int,
    expected_num_players_one_hot: tuple[int, ...],
    remaining_counts: tuple[int, ...],
    opponent_mask: tuple[int, ...],
) -> None:
    env = LexioEnv()
    env.reset(3, seed=0)
    env.step(env.legal_actions()[0])
    observation = env.reset(players, seed=42)

    for array, shape in (
        (observation.hand, (60,)),
        (observation.floor_tiles, (60,)),
        (observation.floor_kind, (8,)),
        (observation.played_tiles, (60,)),
        (observation.opponent_played_tiles, (4, 60)),
        (observation.opponent_remaining_counts, (4,)),
        (observation.num_players_one_hot, (3,)),
        (observation.opponent_mask, (4,)),
    ):
        assert isinstance(array, np.ndarray)
        assert array.shape == shape
        assert array.dtype == np.int8

    assert observation.is_leading is True
    assert type(observation.consecutive_passes) is int
    assert observation.consecutive_passes == 0
    assert not observation.floor_tiles.any()
    assert not observation.floor_kind.any()
    assert not observation.played_tiles.any()
    assert not observation.opponent_played_tiles.any()
    np.testing.assert_array_equal(observation.opponent_remaining_counts, remaining_counts)
    np.testing.assert_array_equal(observation.num_players_one_hot, expected_num_players_one_hot)
    np.testing.assert_array_equal(observation.opponent_mask, opponent_mask)


def test_observation_rotates_public_plays_and_tracks_the_floor_and_passes() -> None:
    cloud, star, moon = deal_by_suit()
    opening_pair = (tile_id(3), tile_id(3, 3))
    higher_pair = (tile_id(7, 2), tile_id(7, 3))
    env = scenario(
        (tuple(tile for tile in cloud if tile not in opening_pair), star, moon),
        floor=PublicMove(0, ActionKind.PAIR, opening_pair),
    )

    after_pass = env.step(action_for(env)).observation
    assert after_pass is not None
    assert after_pass.seat == 2
    assert after_pass.is_leading is False
    assert after_pass.consecutive_passes == 1
    assert tile_ids(after_pass.floor_tiles) == opening_pair
    assert tile_ids(after_pass.floor_kind) == (1,)
    assert tile_ids(after_pass.played_tiles) == opening_pair
    assert tuple(map(tile_ids, after_pass.opponent_played_tiles)) == (opening_pair, (), (), ())
    np.testing.assert_array_equal(after_pass.opponent_remaining_counts, (10, 12, 0, 0))

    play = next(action for action in env.legal_actions() if action.tiles == higher_pair)
    active = env.step(play).observation
    assert active is not None
    assert active.seat == 0
    assert active.consecutive_passes == 0
    assert tile_ids(active.floor_tiles) == higher_pair
    assert tile_ids(active.played_tiles) == (*opening_pair, *higher_pair)
    assert tuple(map(tile_ids, active.opponent_played_tiles)) == ((), higher_pair, (), ())
    np.testing.assert_array_equal(active.opponent_remaining_counts, (12, 10, 0, 0))

    env.step(action_for(env))
    lead = env.step(action_for(env)).observation
    assert lead is not None
    assert lead.seat == 2
    assert lead.is_leading is True
    assert lead.consecutive_passes == 0
    assert not lead.floor_tiles.any()
    assert not lead.floor_kind.any()
    assert tile_ids(lead.played_tiles) == (*opening_pair, *higher_pair)
    assert tuple(map(tile_ids, lead.opponent_played_tiles)) == (opening_pair, (), (), ())
    assert tile_ids(after_pass.played_tiles) == opening_pair


def test_observation_is_identical_when_only_opponents_hidden_tiles_change() -> None:
    cloud, star, moon = deal_by_suit()
    floor = PublicMove(0, ActionKind.SINGLE, (tile_id(4),))
    cloud = tuple(tile for tile in cloud if tile not in floor.tiles)
    original = scenario((cloud, star, moon), floor=floor)
    resampled = scenario(((star[0], *cloud[1:]), (cloud[0], *star[1:]), moon), floor=floor)
    assert original.true_hands() != resampled.true_hands()

    expected = original.step(action_for(original)).observation
    actual = resampled.step(action_for(resampled)).observation
    assert expected is not None and actual is not None
    assert expected.seat == actual.seat == 2
    np.testing.assert_equal(vars(actual), vars(expected))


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
    assert [action.tiles[0] for action in env.legal_actions() if action.kind == ActionKind.SINGLE] == [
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
    assert all(action.kind != ActionKind.PASS for action in env.legal_actions())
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


def test_four_player_settlement_matches_the_example_without_twos() -> None:
    env = LexioEnv()
    hands = tuple(tuple(tile_id(number, suit) for number in range(1, 14)) for suit in range(4))
    env.reset(4, hands=hands)

    # Clear all four 2s together. The Sun seat then leads with its 3.
    for suit in range(4):
        env.step(action_for(env, tile_id(2, suit)))
    for _ in range(3):
        env.step(action_for(env))
    env.step(action_for(env, tile_id(3, 3)))

    plays_by_number = ((range(4, 7), 4), (range(7, 11), 3), ((11, 12), 2), ((13, 1), 1))
    for numbers, playing_seats in plays_by_number:
        for number in numbers:
            for suit in range(4):
                tile = tile_id(number, suit) if suit < playing_seats else None
                assert not env.step(action_for(env, tile)).done

    result = env.step(action_for(env, tile_id(3)))
    assert result.done
    remaining = env.true_hands()
    assert tuple(map(len, remaining)) == (0, 3, 5, 8)
    assert all(tile not in range(tile_id(2), tile_id(3)) for hand in remaining for tile in hand)
    assert result.scores == (16, 4, -4, -16)
    assert result.rewards == pytest.approx((16 / 624, 4 / 624, -4 / 624, -16 / 624))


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
        singles_and_pass = [
            action for action in env.legal_actions()
            if action.kind in (ActionKind.SINGLE, ActionKind.PASS)
        ]
        result = env.step(choices.choice(singles_and_pass))
        if result.done:
            assert result.scores is not None
            assert sum(result.scores) == 0
            assert all(-1 <= reward <= 1 for reward in result.rewards)
            break
    else:
        pytest.fail("The singles round did not finish within 108 turns")


def test_true_hands_returns_current_hands_as_a_separate_seat_ordered_snapshot() -> None:
    env = LexioEnv()
    hands = deal_by_suit()
    observation = env.reset(3, hands=hands)
    original = env.true_hands()
    expected = tuple(tuple(sorted(hand)) for hand in hands)

    result = env.step(action_for(env, tile_id(4)))
    assert original == expected
    assert env.true_hands() == (
        tuple(tile for tile in expected[0] if tile != tile_id(4)),
        expected[1],
        expected[2],
    )
    assert tile_ids(observation.hand) == expected[0]
    assert result.observation is not None
    assert tile_ids(result.observation.hand) == expected[1]


def test_from_sample_replays_the_floor_and_a_partial_pass_streak() -> None:
    cloud, star, moon = deal_by_suit()
    env = LexioEnv()
    env.reset(3, hands=(star, moon, cloud))
    env.step(action_for(env, tile_id(4)))
    expected = env.step(action_for(env)).observation
    assert expected is not None and expected.consecutive_passes == 1
    history = env.public_history()

    restored = LexioEnv.from_sample(history, env.true_hands())
    assert history.starting_player == 2
    assert [(move.seat, move.kind, move.tiles) for move in history.moves] == [
        (2, ActionKind.SINGLE, (tile_id(4),)),
        (0, ActionKind.PASS, ()),
    ]
    assert restored.current_player == env.current_player == 1
    actual = restored.observe()
    assert actual is not None
    np.testing.assert_equal(vars(actual), vars(expected))
    actual.hand.fill(0)
    assert restored.public_history() == history
    again = restored.observe()
    assert again is not None
    np.testing.assert_equal(vars(again), vars(expected))
    assert restored.true_hands() == env.true_hands()
    assert restored.legal_actions() == env.legal_actions()
    assert action_for(restored, tile_id(4, 2)).kind == ActionKind.SINGLE
    assert all(action.tiles != (tile_id(3, 2),) for action in restored.legal_actions())

    restored.step(action_for(restored))
    assert restored.current_player == 2
    assert action_for(restored, tile_id(3)).kind == ActionKind.SINGLE
    assert all(action.kind != ActionKind.PASS for action in restored.legal_actions())
    assert len(history.moves) == 2


def test_from_sample_uses_sampled_hidden_tiles() -> None:
    env = LexioEnv()
    cloud, star, moon = deal_by_suit()
    env.reset(3, hands=(cloud, star, moon))
    env.step(action_for(env, tile_id(4)))
    cloud, star, moon = env.true_hands()
    sampled = ((star[0], *cloud[1:]), (cloud[0], *star[1:]), moon)

    restored = LexioEnv.from_sample(env.public_history(), sampled)
    assert restored.true_hands() == tuple(tuple(sorted(hand)) for hand in sampled)
    assert restored.current_player == 1


def test_from_sample_rejects_inconsistent_hands_and_history() -> None:
    env = LexioEnv()
    env.reset(3, hands=deal_by_suit())
    env.step(action_for(env, tile_id(4)))
    env.step(action_for(env, tile_id(5, 1)))
    history = env.public_history()
    cloud, star, moon = env.true_hands()
    lead, follow = history.moves

    with pytest.raises(ValueError):
        LexioEnv.from_sample(history, (cloud[:-1], star, moon))
    with pytest.raises(ValueError):
        LexioEnv.from_sample(history, ((tile_id(4), *cloud[1:]), star, moon))
    with pytest.raises(ValueError):
        LexioEnv.from_sample(replace(history, starting_player=1), (cloud, star, moon))
    with pytest.raises(ValueError):
        LexioEnv.from_sample(replace(history, moves=(follow, lead)), (cloud, star, moon))

    # The reconstructed initial deal is unchanged, but the lower tile cannot follow 4.
    lower = replace(follow, tiles=(tile_id(3, 1),))
    remaining_star = tuple(tile for tile in star if tile != tile_id(3, 1)) + follow.tiles
    with pytest.raises(ValueError):
        LexioEnv.from_sample(replace(history, moves=(lead, lower)), (cloud, remaining_star, moon))


def test_clone_can_play_and_reset_without_changing_the_original() -> None:
    env = LexioEnv()
    env.reset(3, hands=deal_by_suit())
    env.step(action_for(env, tile_id(4)))
    history = env.public_history()
    hands = env.true_hands()
    actions = env.legal_actions()

    copy = env.clone()
    assert copy.current_player == 1
    assert copy.legal_actions() == actions
    copy.step(action_for(copy, tile_id(4, 1)))
    assert copy.current_player == 2
    assert tile_id(4, 1) not in copy.true_hands()[1]
    assert len(copy.public_history().moves) == 2
    copy.reset(4, seed=0)
    assert copy.public_history().moves == ()

    assert env.current_player == 1
    assert env.legal_actions() == actions
    assert env.true_hands() == hands
    assert env.public_history() == history


def test_scenario_sets_up_a_lead_after_every_other_seat_passes() -> None:
    cloud, star, moon = deal_by_suit()
    opening = PublicMove(0, ActionKind.SINGLE, (tile_id(4),))
    floor = PublicMove(1, ActionKind.SINGLE, (tile_id(4, 1),))
    env = scenario(
        (
            tuple(tile for tile in cloud if tile not in opening.tiles),
            tuple(tile for tile in star if tile not in floor.tiles),
            moon,
        ),
        earlier_moves=(opening,),
        floor=floor,
        passes=(2, 0),
        leading=True,
    )

    assert env.current_player == 1
    assert action_for(env, tile_id(3, 1)).kind == ActionKind.SINGLE
    assert all(action.kind != ActionKind.PASS for action in env.legal_actions())


def test_scenario_allows_a_seat_to_rejoin_after_passing() -> None:
    cloud, star, moon = deal_by_suit()
    floor = PublicMove(0, ActionKind.SINGLE, (tile_id(4),))
    env = scenario(
        (tuple(tile for tile in cloud if tile not in floor.tiles), star, moon),
        floor=floor,
        passes=(1,),
        leading=False,
    )

    env.step(action_for(env, tile_id(4, 2)))
    env.step(action_for(env))
    assert env.current_player == 1
    env.step(action_for(env, tile_id(4, 3)))
    assert env.current_player == 2
