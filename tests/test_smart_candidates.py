from dataclasses import replace
from random import Random

import pytest

from lexio_rl import ActionKind, LexioEnv
from lexio_rl._legacy_agents import SmartAgent
from lexio_rl.evaluation import (
    CONFIRMATION_SCHEDULE, DEVELOPMENT_SCHEDULE, agent_rng, evaluate, evaluation_seed,
)
from lexio_rl.smart_candidates import ExperimentalSmartAgent, OriginalSmartAgent, weighted_count
from lexio_scenarios import following_single_scenario, leading_scenario, tile_id as t


def observed_with_counts(env, counts):
    observation = env.observe()
    changed = observation.opponent_remaining_counts.copy()
    changed[:2] = counts
    return replace(observation, opponent_remaining_counts=changed)


def test_original_is_behaviorally_unchanged_and_has_distinct_name():
    env = LexioEnv()
    observation = env.reset(3, seed=42)
    for _ in range(100):
        legal = env.legal_actions()
        actual = OriginalSmartAgent().select_action(observation, legal, Random(1))
        assert actual == SmartAgent().select_action(observation, legal, Random(999))
        result = env.step(actual)
        if result.done:
            break
        observation = result.observation
    assert OriginalSmartAgent().name != SmartAgent().name


@pytest.mark.parametrize("variant", ["A", "C"])
def test_emergency_breaks_pair_using_weakest_winner(variant):
    env = following_single_scenario((t(5), t(5, 1), t(4)), t(4, 3))
    observation = observed_with_counts(env, [3, 10])
    legal = env.legal_actions()
    assert SmartAgent().select_action(observation, legal, Random()).kind == ActionKind.PASS
    assert ExperimentalSmartAgent(variant).select_action(observation, legal, Random()).tiles == (t(5),)
    safe = observed_with_counts(env, [4, 10])
    assert ExperimentalSmartAgent(variant).select_action(safe, legal, Random()).kind == ActionKind.PASS


def test_b_preserves_pair_even_in_emergency():
    env = following_single_scenario((t(5), t(5, 1), t(4)), t(4, 3))
    observation = observed_with_counts(env, [3, 10])
    assert ExperimentalSmartAgent("B").select_action(observation, env.legal_actions(), Random()).kind == ActionKind.PASS


@pytest.mark.parametrize("variant", ["B", "C", "D"])
def test_risk_spends_a_two_when_original_small_play_retains_high_exposure(variant):
    # Two 2s form a pair: original leads the ordinary singleton; risk policy sheds the pair.
    env = leading_scenario((t(2), t(2, 1), t(4), t(6, 1), t(8, 2), t(9, 3)))
    observation = observed_with_counts(env, [10, 10])
    legal = env.legal_actions()
    assert SmartAgent().select_action(observation, legal, Random()).tiles == (t(4),)
    chosen = ExperimentalSmartAgent(variant).select_action(observation, legal, Random())
    assert chosen.tiles == (t(2), t(2, 1))
    assert weighted_count((t(2), t(2, 1), t(4), t(6, 1), t(8, 2), t(9, 3))) == 24


def test_risk_preserves_useful_large_ordinary_group():
    env = leading_scenario((*tuple(t(n) for n in range(3, 8)), t(2, 1), t(9, 2)))
    observation = observed_with_counts(env, [10, 10])
    chosen = ExperimentalSmartAgent("C").select_action(observation, env.legal_actions(), Random())
    assert chosen.tiles == tuple(t(n) for n in range(3, 8))


@pytest.mark.parametrize("variant", ["A", "B", "C", "D"])
def test_immediate_finish_precedes_every_experimental_rule(variant):
    env = following_single_scenario((t(2),), t(9, 3))
    assert ExperimentalSmartAgent(variant).select_action(env.observe(), env.legal_actions(), Random()).tiles == (t(2),)


@pytest.mark.parametrize("variant", ["A", "B", "C", "D"])
def test_candidate_rounds_are_legal_deterministic_and_order_independent(variant):
    bot = ExperimentalSmartAgent(variant)
    for seed in range(3):
        env = LexioEnv()
        observation = env.reset(3, seed=seed)
        for _ in range(108):
            legal = env.legal_actions()
            action = bot.select_action(observation, legal, Random(0))
            assert action in legal
            assert bot.select_action(observation, tuple(reversed(legal)), Random(999)) == action
            result = env.step(action)
            if result.done:
                break
            observation = result.observation
        else:
            pytest.fail("Round did not terminate")


def test_schedules_have_distinct_seed_ranges_and_reproducible_streams():
    for players in (3, 4, 5):
        for deal in (0, 1, (1 << 64) - 1):
            official = evaluation_seed(deal, players)
            dev, confirmation = DEVELOPMENT_SCHEDULE.seed(deal, players), CONFIRMATION_SCHEDULE.seed(deal, players)
            assert (1 << 64) < official < dev < confirmation
        assert DEVELOPMENT_SCHEDULE.deal(0, players) != CONFIRMATION_SCHEDULE.deal(0, players)
        first = DEVELOPMENT_SCHEDULE.rng(0, 0, 0, players)
        other = DEVELOPMENT_SCHEDULE.rng(0, 0, 0, players)
        assert first.getstate() == other.getstate()
        assert first.getstate() != agent_rng(0, 0, 0, players).getstate()
        assert first.getstate() != DEVELOPMENT_SCHEDULE.rng(0, 1, 0, players).getstate()
    with pytest.raises(ValueError):
        DEVELOPMENT_SCHEDULE.seed(1 << 64)


def test_schedule_prefix_and_policy_names_do_not_change_opponent_streams(tmp_path):
    from lexio_rl.agents import RandomAgent
    from lexio_rl.smart_experiments import load_rows

    evaluate(RandomAgent, [RandomAgent], tmp_path / "long", num_deals=2, schedule=DEVELOPMENT_SCHEDULE)
    evaluate(RandomAgent, [RandomAgent], tmp_path / "short", num_deals=1, schedule=DEVELOPMENT_SCHEDULE)
    clean = lambda row: {key: value for key, value in row.items() if "time" not in key}
    assert [clean(row) for row in load_rows(tmp_path / "short")] == [
        clean(row) for row in load_rows(tmp_path / "long") if row["deal_id"] == "0"
    ]


def test_d_falls_back_before_emergency_without_blindly_using_strongest():
    env = following_single_scenario((t(5), t(5, 1), t(4)), t(4, 3))
    observation = observed_with_counts(env, [4, 10])
    legal = env.legal_actions()
    assert ExperimentalSmartAgent("C").select_action(observation, legal, Random()).kind == ActionKind.PASS
    assert ExperimentalSmartAgent("D").select_action(observation, legal, Random()).tiles == (t(5),)
