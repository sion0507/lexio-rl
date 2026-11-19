from itertools import chain
from random import Random

import numpy as np
import pytest

from lexio_rl import LexioEnv, PublicHistory, StepResult
from lexio_scenarios import tile_ids


def _assert_same_step(actual: StepResult, expected: StepResult) -> None:
    assert (actual.done, actual.scores, actual.rewards) == (
        expected.done,
        expected.scores,
        expected.rewards,
    )
    if expected.observation is None:
        assert actual.observation is None
    else:
        assert actual.observation is not None
        np.testing.assert_equal(vars(actual.observation), vars(expected.observation))


def _play_round(players: int, deck_size: int, seed: int) -> tuple[PublicHistory, tuple[int, ...]]:
    env = LexioEnv()
    assert env.observe() is None
    observation = env.reset(players, seed=seed)
    random_actions = Random(seed)
    deck = list(range(deck_size))
    score_scale = 16 * (players - 1) * (deck_size // players)

    # Each non-pass plays at least one tile and permits at most players - 1 passes.
    for turn in range(deck_size * players):
        hands = env.true_hands()
        history = env.public_history()
        played = sorted(tile for move in history.moves for tile in move.tiles)
        assert sorted(chain.from_iterable((*hands, played))) == deck
        assert tile_ids(observation.played_tiles) == tuple(played)

        seat = observation.seat
        assert env.current_player == seat
        assert tile_ids(observation.hand) == hands[seat]
        opponent_counts = [len(hands[(seat + offset) % players]) for offset in range(1, players)]
        assert observation.opponent_remaining_counts.tolist() == opponent_counts + [0] * (5 - players)

        actions = env.legal_actions()
        assert actions
        action = random_actions.choice(actions)

        preview_results = []
        if turn % 7 == 1:
            for alternative in (env.clone(), LexioEnv.from_sample(history, hands)):
                assert alternative.current_player == seat
                current = alternative.observe()
                assert current is not None
                np.testing.assert_equal(vars(current), vars(observation))
                alternative_actions = alternative.legal_actions()
                assert alternative_actions == actions
                for actual, expected in zip(alternative_actions, actions, strict=True):
                    assert actual.rank_key == expected.rank_key
                    np.testing.assert_equal(vars(actual.features), vars(expected.features))
                preview_results.append(alternative.step(action))
            assert env.true_hands() == hands
            assert env.public_history() == history
            assert env.current_player == seat

        result = env.step(action)
        for preview in preview_results:
            _assert_same_step(preview, result)
        if result.done:
            final_history = env.public_history()
            final_hands = env.true_hands()
            final_plays = (tile for move in final_history.moves for tile in move.tiles)
            assert sorted(chain.from_iterable((*final_hands, final_plays))) == deck
            assert [index for index, hand in enumerate(final_hands) if not hand] == [seat]
            assert env.current_player is None
            assert env.observe() is None
            assert env.legal_actions() == ()
            assert result.observation is None
            assert result.scores is not None and len(result.scores) == players
            assert sum(result.scores) == 0
            assert result.rewards == tuple(score / score_scale for score in result.scores)
            assert all(-1 <= reward <= 1 for reward in result.rewards)
            return final_history, result.scores

        assert result.observation is not None
        assert result.scores is None
        assert result.rewards == (0.0,) * players
        observation = result.observation

    pytest.fail(f"{players}-player round with seed {seed} exceeded {deck_size * players} turns")


@pytest.mark.parametrize(("players", "deck_size"), [(3, 36), (4, 52), (5, 60)])
@pytest.mark.parametrize("seed", range(10))
def test_random_round_preserves_invariants_and_replays_deterministically(
    players: int, deck_size: int, seed: int
) -> None:
    first = _play_round(players, deck_size, seed)
    assert _play_round(players, deck_size, seed) == first
