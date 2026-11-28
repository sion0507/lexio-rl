"""Spec 7 (#62): full-information value net, B4 search agent and its evaluation-only run."""
from dataclasses import replace
from random import Random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lexio_rl.agents import SmartAgent
from lexio_rl.environment import ActionKind
from lexio_rl.evaluation import evaluate
from lexio_rl.training.b4 import (
    FULL_INPUT_DIM, B4SearchEvaluator, FullValueNet, FullValueTrainer, SearchAgent, check_search_options,
    full_value_input,
)
from lexio_rl.training.ppo import PPOTrainer
from lexio_rl.belief import unseen_tiles
from lexio_rl.training.b3 import sampler_constraints
from lexio_rl.training.b2 import ClassifierInput
from lexio_scenarios import leading_scenario, tile_id
from test_b3 import b3_context
from test_ppo_trainer import ppo_context

SEARCH = {"sampler": "vae", "search_samples": 4, "search_candidates": 4, "search_depth": 2, "search_tau": 0.0}


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("b4")
    b3 = PPOTrainer(b3_context(tmp / "b3"))
    b3.train(2)
    b3.save(tmp / "b3-final")
    b0 = PPOTrainer(ppo_context(tmp / "b0"))
    b0.save(tmp / "b0-final")
    return tmp, b3, b0


def constant_value(value):
    net = FullValueNet()
    for parameter in net.parameters():
        torch.nn.init.zeros_(parameter)
    net.net[-1].bias.data.fill_(value)
    return net.eval()


def agent(models, value=-1.0, **options):
    _, b3, b0 = models
    o = {**SEARCH, **options}
    return SearchAgent(b3.model.eval(), b3.belief, b0.model.eval(), constant_value(value), o["sampler"],
                       o["search_samples"], o["search_candidates"], o["search_depth"], o["search_tau"])


@pytest.mark.parametrize("sampler", ["vae", "b2", "pimc"])
def test_search_takes_the_round_ending_play_when_every_other_leaf_is_bad(models, sampler):
    env = leading_scenario((tile_id(5, 0), tile_id(5, 1)))       # a pair finishes the round
    observation, legal = env.observe(), env.legal_actions()
    assert len(legal) == 3
    search = agent(models, sampler=sampler)
    pick = search.select_action(observation, legal, Random(0), public_history=env.public_history())
    assert pick.kind == ActionKind.PAIR and search.stats.searches == 1


@pytest.mark.parametrize("sampler", ["vae", "b2", "pimc"])
def test_every_sampler_draws_worlds_with_the_actual_counts(models, sampler):
    env = leading_scenario((tile_id(5, 0), tile_id(7, 1), tile_id(8, 2)))
    observation, history = env.observe(), env.public_history()
    search = agent(models, sampler=sampler)
    owners = search.worlds(ClassifierInput.build(observation, history), observation, history,
                           torch.Generator().manual_seed(0))
    counts, _ = sampler_constraints(observation, history)
    unseen = unseen_tiles(observation).astype(bool)
    assert owners.shape == (4, 60) and (owners[:, ~unseen] == -1).all()
    for slot, count in enumerate(counts):
        assert ((owners == slot).sum(axis=1) == count).all()


def test_a_large_tau_skips_the_search_and_plays_the_policy_argmax(models):
    env = leading_scenario((tile_id(5, 0), tile_id(7, 1), tile_id(8, 2)))
    search = agent(models, search_tau=1e9)
    pick = search.select_action(env.observe(), env.legal_actions(), Random(0), public_history=env.public_history())
    assert search.stats.searches == 0 and search.stats.decisions == 1 and pick in env.legal_actions()
    assert search.name == "B4-tau1e+09"


def test_full_value_trainer_fits_holds_out_and_reloads(models, tmp_path):
    tmp, _, _ = models
    options = {"value_learning_rate": 1e-3, "value_batch_size": 32, "value_epochs": 2, "value_holdout": 0.25}
    context = replace(ppo_context(tmp_path), options=options, dependency_checkpoints={"S2-B3-x-s1": tmp / "b3-final"})
    trainer = FullValueTrainer(context)
    metrics = trainer.train(4)
    assert metrics["value_samples"] > 0 and np.isfinite(metrics["value_val_mse"])
    with pytest.raises(ValueError, match="one chunk"):
        trainer.train(1)
    trainer.save(tmp_path / "value")
    again = FullValueTrainer(context)
    again.load(tmp_path / "value")
    x = torch.zeros(1, FULL_INPUT_DIM)
    assert torch.equal(trainer.net.eval()(x.to(trainer.device)), again.net.eval()(x.to(again.device)))
    env = leading_scenario((tile_id(5, 0),))
    assert full_value_input(env.observe(), env.true_hands()).shape == (FULL_INPUT_DIM,)


def test_b4_search_run_evaluates_against_smart_and_writes_search_csv(models, tmp_path):
    tmp, _, _ = models
    value = replace(ppo_context(tmp_path), options={"value_learning_rate": 1e-3, "value_batch_size": 32,
                    "value_epochs": 1, "value_holdout": 0.5}, dependency_checkpoints={"S2-B3-x-s1": tmp / "b3-final"})
    fitted = FullValueTrainer(value)
    fitted.train(2)
    fitted.save(tmp_path / "value-final")
    deps = {"S2-B3-x-s1": tmp / "b3-final", "S1-PPO-x-s1": tmp / "b0-final", "S2-VF-x-s1": tmp_path / "value-final"}
    context = replace(ppo_context(tmp_path), options={**SEARCH, "sampler": "pimc"}, dependency_checkpoints=deps)
    run = B4SearchEvaluator(context)
    hook = run.final_evaluation_hook()
    metrics = evaluate(run.agent_factory(), [SmartAgent], tmp_path / "eval", num_deals=1, observer=hook.observe)
    hook.write(tmp_path / "eval")
    assert metrics[0].agent == "B4-PIMC" and metrics[0].rounds == 3
    rows = (tmp_path / "eval" / "search.csv").read_text().splitlines()
    assert rows[0].startswith("decisions,searches") and int(rows[1].split(",")[1]) > 0
    with pytest.raises(ValueError):
        check_search_options({**SEARCH, "sampler": "oracle"})
    with pytest.raises(ValueError, match="depends_on"):
        B4SearchEvaluator(replace(context, dependency_checkpoints={"a": tmp / "b3-final"}))
