from random import Random

import pytest

from lexio_rl import ActionKind
from lexio_rl.agents import GreedyAgent
from lexio_rl._legacy_agents import SmartAgent
from lexio_scenarios import following_combination_scenario, leading_scenario, tile_id as t


@pytest.mark.parametrize("kind,floor,response", [
    (ActionKind.PAIR, (t(1), t(1, 1)), (t(2), t(2, 1))),
    (ActionKind.TRIPLE, (t(1), t(1, 1), t(1, 2)), (t(2), t(2, 1), t(2, 2))),
    (ActionKind.STRAIGHT_FLUSH, tuple(t(n) for n in range(3, 8)), tuple(t(n, 1) for n in range(3, 8))),
])
def test_greedy_responds_with_lowest_winning_combination(kind, floor, response):
    env = following_combination_scenario(kind, floor, response)
    action = GreedyAgent().select_action(env.observe(), env.legal_actions(), Random(0))
    assert action.tiles == response


def test_smart_repeats_five_card_extraction_before_smaller_groups():
    low = tuple(t(n) for n in range(3, 8))
    high = tuple(t(n, 1) for n in range(4, 9))
    env = leading_scenario((*low, *high, t(1, 2)))
    first = SmartAgent().select_action(env.observe(), env.legal_actions(), Random(0))
    assert first.tiles == low
    env.step(first)
    # Have both opponents pass to return the lead, preserving the second five-card group.
    for _ in range(2):
        env.step(next(action for action in env.legal_actions() if action.kind == ActionKind.PASS))
    second = SmartAgent().select_action(env.observe(), env.legal_actions(), Random(999))
    assert second.tiles == high
