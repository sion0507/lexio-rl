import ast
import gzip
import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from random import Random

import pytest

from frozen_reference import REFERENCE, validated_d
from lexio_rl import LexioEnv
from lexio_rl.agents import LegacySmartAgent, RandomAgent, SmartAgent
from lexio_rl.evaluation import agent_rng, evaluation_deal
from lexio_rl.smart_candidates import ExperimentalSmartAgent

FIXTURES = Path(__file__).parent / "fixtures" / "smart_d_v1"
SOURCE = Path(__file__).parents[1] / "src" / "lexio_rl"


def signature(action):
    return int(action.kind), action.tiles, action.rank_key


def test_public_smart_is_the_fixed_approved_policy():
    smart = SmartAgent()
    assert smart.name == "Smart" and smart.variant == "D"
    assert smart.select_action.__func__ is ExperimentalSmartAgent.select_action
    with pytest.raises(TypeError):
        SmartAgent("A")
    with pytest.raises(FrozenInstanceError):
        smart.variant = "A"
    assert LegacySmartAgent().name == "SmartLegacy-D44"


def test_legacy_source_and_experimental_logic_are_identical_to_validated_sources():
    original = (REFERENCE / "agents.py").read_text(encoding="utf-8")
    legacy = (SOURCE / "_legacy_agents.py").read_text(encoding="utf-8")
    assert hashlib.sha256(legacy.encode()).digest() == hashlib.sha256(original.encode()).digest()
    current = ast.parse((SOURCE / "smart_candidates.py").read_text(encoding="utf-8"))
    for node in current.body:
        if isinstance(node, ast.ImportFrom) and node.module == "_legacy_agents":
            node.module = "agents"  # Only this import binding changed; all decision logic is identical.
    historical = ast.parse((REFERENCE / "smart_candidates.py").read_text(encoding="utf-8"))
    assert ast.dump(current) == ast.dump(historical)


@pytest.mark.parametrize("deal_id", [0, 1, 17, 1510, 3275])
@pytest.mark.parametrize("evaluated_seat", [0, 1, 2])
def test_production_matches_archived_validated_d_on_every_observed_turn(deal_id, evaluated_seat):
    env = LexioEnv()
    observation = env.reset(3, hands=evaluation_deal(deal_id))
    production, reference = SmartAgent(), validated_d()
    streams = [agent_rng(deal_id, evaluated_seat, seat) for seat in range(3)]
    while True:
        legal = env.legal_actions()
        seat = observation.seat
        if seat == evaluated_seat:
            before = streams[seat].getstate()
            actual = production.select_action(observation, legal, streams[seat])
            reference_rng = Random()
            reference_rng.setstate(before)
            expected = reference.select_action(observation, legal, reference_rng)
            assert signature(actual) == signature(expected)
            assert streams[seat].getstate() == reference_rng.getstate()
        else:
            actual = RandomAgent().select_action(observation, legal, streams[seat])
        result = env.step(actual)
        if result.done:
            break
        observation = result.observation


@pytest.mark.parametrize("deal_id,seat", [(1510, 1), (3275, 2)])
def test_frozen_behavior_matches_the_pre_adoption_trajectory(deal_id, seat):
    with gzip.open(FIXTURES / f"deal-{deal_id}-seat-{seat}-D.json.gz", "rt", encoding="utf-8") as file:
        fixture = json.load(file)
    env = LexioEnv()
    observation = env.reset(3, hands=fixture["initial_hands"])
    smart = SmartAgent()
    for turn in fixture["turns"]:
        assert observation.seat == turn["seat"]
        legal = env.legal_actions()
        recorded = turn["chosen"]
        if observation.seat == seat:
            actual = smart.select_action(observation, legal, Random(123))
            assert actual.kind.name == recorded["kind"]
            assert list(actual.tiles) == recorded["tiles"]
            assert list(actual.rank_key) == recorded["rank_key"]
        else:
            actual = next(action for action in legal
                          if action.kind.name == recorded["kind"] and list(action.tiles) == recorded["tiles"])
        result = env.step(actual)
        observation = result.observation
    assert result.done and list(result.scores) == fixture["scores"]
    assert [list(hand) for hand in env.true_hands()] == fixture["terminal_hands"]
