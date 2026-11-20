from collections import Counter
from random import Random

import pytest

from lexio_rl import ActionKind, LexioEnv
from lexio_rl.agents import RandomAgent


@pytest.mark.parametrize("following", [False, True])
def test_random_is_uniform_legal_and_reproducible_including_pass(following: bool) -> None:
    env = LexioEnv()
    observation = env.reset(3, seed=19)
    if following:
        result = env.step(env.legal_actions()[0])
        observation = result.observation
    assert observation is not None
    actions = env.legal_actions()
    assert any(action.kind == ActionKind.PASS for action in actions) == following
    bot = RandomAgent()
    assert bot.name == "Random"
    first, second = Random(71), Random(71)
    draws = [bot.select_action(observation, actions, first) for _ in range(10_000)]
    assert draws == [bot.select_action(observation, actions, second) for _ in range(10_000)]
    counts = Counter(draws)
    assert set(counts) == set(actions)
    expected = len(draws) / len(actions)
    assert all(abs(count - expected) < expected * 0.25 for count in counts.values())


def test_random_rejects_empty_actions() -> None:
    observation = LexioEnv().reset(3, seed=1)
    with pytest.raises(ValueError, match="at least one"):
        RandomAgent().select_action(observation, (), Random(1))
