from dataclasses import replace
from random import Random

import pytest

from lexio_rl import ActionKind
from lexio_rl.agents import GreedyAgent, RandomAgent
from lexio_rl._legacy_agents import SmartAgent
from lexio_rl.evaluation import evaluate
from lexio_scenarios import following_single_scenario, leading_scenario, tile_id as t


def choose(agent, env):
    observation = env.observe()
    actions = env.legal_actions()
    chosen = agent.select_action(observation, actions, Random(0))
    assert chosen in actions
    assert agent.select_action(observation, tuple(reversed(actions)), Random(999)) == chosen
    return chosen


def test_greedy_leads_lowest_single_even_when_a_large_combination_exists():
    env = leading_scenario((t(4), t(4, 1), t(5), t(6), t(7), t(8), t(2)))
    assert choose(GreedyAgent(), env).tiles == (t(4),)


def test_greedy_follows_lowest_winning_single_and_only_passes_when_forced():
    env = following_single_scenario((t(5), t(6), t(1)), t(4, 3))
    assert choose(GreedyAgent(), env).tiles == (t(5),)
    env = following_single_scenario((t(4), t(5)), t(2, 3))
    assert choose(GreedyAgent(), env).kind == ActionKind.PASS


def test_smart_prefers_highest_kind_before_lowest_rank_in_decomposition():
    # A straight flush competes with lower-ranked five-card combinations.
    hand = tuple(t(n) for n in (3, 4, 5, 6, 7)) + (t(3, 1), t(3, 2), t(4, 1), t(4, 2), t(9, 3))
    chosen = choose(SmartAgent(), leading_scenario(hand))
    assert chosen.kind == ActionKind.STRAIGHT_FLUSH
    assert chosen.tiles == tuple(t(n) for n in (3, 4, 5, 6, 7))


def test_smart_picks_lowest_rank_within_five_card_kind():
    hand = tuple(t(n) for n in (3, 4, 5, 6, 7, 8)) + (t(9, 1),)
    assert choose(SmartAgent(), leading_scenario(hand)).tiles == tuple(t(n) for n in (3, 4, 5, 6, 7))


def test_smart_decomposes_triples_then_pairs_and_leads_largest_ordinary_group():
    hand = (t(4), t(4, 1), t(4, 2), t(6), t(9), t(1))
    assert choose(SmartAgent(), leading_scenario(hand)).tiles == (t(4), t(4, 1), t(4, 2))
    hand = (t(4), t(4, 1), t(6), t(6, 1), t(9), t(1))
    assert choose(SmartAgent(), leading_scenario(hand)).tiles == (t(4), t(4, 1))


def test_smart_avoids_high_groups_when_leading_but_must_play_if_all_are_high():
    hand = (t(2), t(2, 1), t(2, 2), t(1), t(1, 1), t(4))
    assert choose(SmartAgent(), leading_scenario(hand)).tiles == (t(4),)
    hand = (t(1), t(1, 1), t(2), t(2, 1))
    assert choose(SmartAgent(), leading_scenario(hand)).tiles == (t(1), t(1, 1))


def test_smart_finishes_even_with_high_tiles_and_zero_thresholds():
    env = following_single_scenario((t(2),), t(9, 3))
    assert choose(SmartAgent(0, 0), env).tiles == (t(2),)
    env = leading_scenario((t(1), t(1, 1)))
    assert choose(SmartAgent(0, 0), env).tiles == (t(1), t(1, 1))


def test_smart_does_not_break_a_pair_to_follow_a_single():
    env = following_single_scenario((t(5), t(5, 1), t(4)), t(4, 3))
    assert choose(GreedyAgent(), env).tiles == (t(5),)
    assert choose(SmartAgent(), env).kind == ActionKind.PASS


def test_smart_follows_lowest_ordinary_group_or_passes():
    env = following_single_scenario((t(5), t(6), t(1)), t(4, 3))
    assert choose(SmartAgent(), env).tiles == (t(5),)
    env = following_single_scenario((t(4), t(5)), t(2, 3))
    assert choose(SmartAgent(), env).kind == ActionKind.PASS


@pytest.mark.parametrize("hand_size", [4, 5])
def test_smart_own_threshold_boundary(hand_size):
    hand = (t(2), t(4), t(5), t(6, 1), t(7, 2))[:hand_size]
    env = following_single_scenario(hand, t(9, 3))
    action = choose(SmartAgent(), env)
    assert action.tiles == ((t(2),) if hand_size == 4 else ())


@pytest.mark.parametrize("opponent_count", [3, 4])
def test_smart_opponent_threshold_boundary_and_masks(opponent_count):
    env = following_single_scenario((t(2), t(4), t(5), t(6, 1), t(7, 2)), t(9, 3))
    observation = env.observe()
    # Change only public count inputs to exercise exact boundaries, including empty slots.
    counts = observation.opponent_remaining_counts.copy()
    counts[:2] = [opponent_count, 10]
    observation = replace(observation, opponent_remaining_counts=counts)
    action = SmartAgent().select_action(observation, env.legal_actions(), Random(1))
    assert action.tiles == ((t(2),) if opponent_count == 3 else ())


@pytest.mark.parametrize("evaluated,opponent", [(GreedyAgent, SmartAgent), (SmartAgent, GreedyAgent), (SmartAgent, RandomAgent)])
def test_rule_agents_run_through_harness(tmp_path, evaluated, opponent):
    metrics = evaluate(evaluated, [opponent], tmp_path, num_deals=2)
    assert metrics[0].rounds == 6


def test_smart_config_validation():
    with pytest.raises(ValueError):
        SmartAgent(-1, 4)
