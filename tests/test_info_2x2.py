"""#66 2x2: the two search cells differ only in the hands (scripts/info_2x2.py)."""

import sys
from pathlib import Path
from random import Random

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from info_2x2 import redeal, rollout_values  # noqa: E402

from lexio_rl import LexioEnv  # noqa: E402
from lexio_rl.agents import SmartAgent  # noqa: E402
from lexio_rl.training.network import LexioActionScorer  # noqa: E402


def test_same_worlds_same_random_streams_give_the_same_values_and_redeal_keeps_counts():
    torch.manual_seed(0)
    model = LexioActionScorer(dim=32, heads=4).eval()
    env = LexioEnv()
    observation = env.reset(3, seed=5)
    for _ in range(4):
        observation = env.step(SmartAgent().select_action(observation, env.legal_actions(), Random(0))).observation
    seat, history, hands, legal = observation.seat, env.public_history(), env.true_hands(), env.legal_actions()
    worlds = [hands] * 4
    a = rollout_values(model, history, worlds, seat, legal, rollout_seed=7)
    assert a == rollout_values(model, history, worlds, seat, legal, rollout_seed=7)
    assert a != rollout_values(model, history, worlds, seat, legal, rollout_seed=8) or len(legal) == 1
    other = redeal(seat, hands, Random(1), history.starting_player)
    assert other[seat] == hands[seat] and [len(h) for h in other] == [len(h) for h in hands]
    assert sorted(t for s, h in enumerate(other) if s != seat for t in h) == \
        sorted(t for s, h in enumerate(hands) if s != seat for t in h)
