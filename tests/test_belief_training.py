"""Spec 5 (#42~#44): belief levels on the stage-1 trainers through the shared input path."""
from dataclasses import replace
from random import Random

import pytest

torch = pytest.importorskip("torch")

from lexio_rl import LexioEnv
from lexio_rl.agents import RandomAgent
from lexio_rl.belief import B1_DIM, b1_features
from lexio_rl.evaluation import evaluate
from lexio_rl.training import mc_q as mc_q_module
from lexio_rl.training.mc_q import MonteCarloQTrainer
from lexio_rl.training.network import PUBLIC_DIM, encode_observation
from lexio_rl.training.q_learning import QLearningTrainer
from lexio_rl.training.sarsa import SarsaTrainer
from test_mc_q import small_context

TRAINERS = (MonteCarloQTrainer, SarsaTrainer, QLearningTrainer)


def context(tmp_path, level=None, **extra):
    base = small_context(tmp_path)
    options = dict(base.options, **extra)
    if level is not None:
        options["belief_level"] = level
    return replace(base, options=options)


def td_context(tmp_path, level=None, **extra):
    return context(tmp_path, level, target_update_interval=2, **extra)


def make(cls, tmp_path, level=None, **extra):
    factory = context if cls is MonteCarloQTrainer else td_context
    return cls(factory(tmp_path, level, **extra))


def test_unknown_belief_level_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="belief_level"):
        make(MonteCarloQTrainer, tmp_path, "b9")


@pytest.mark.parametrize("cls", TRAINERS, ids=lambda c: c.__name__)
def test_explicit_none_is_stage1_and_loads_a_stage1_checkpoint(tmp_path, cls):
    stage1 = make(cls, tmp_path)
    stage1.train(1)
    stage1.save(tmp_path / "stage1")
    explicit = make(cls, tmp_path, "none")
    assert explicit.model.public_mlp[0].in_features == PUBLIC_DIM
    explicit.load(tmp_path / "stage1")
    assert all(torch.equal(a, b) for a, b in zip(stage1.model.state_dict().values(),
                                                 explicit.model.state_dict().values()))
    agent = explicit.agent_factory()()
    assert agent.name == stage1.agent_factory()().name
    assert not hasattr(agent, "wants_public_history") and not hasattr(agent, "privileged")


@pytest.mark.parametrize("cls", TRAINERS, ids=lambda c: c.__name__)
def test_b1_widens_only_the_public_mlp_and_declares_public_history(tmp_path, cls):
    trainer = make(cls, tmp_path, "b1")
    stage1 = make(cls, tmp_path)
    assert trainer.model.public_mlp[0].in_features == PUBLIC_DIM + B1_DIM == 482
    shapes = {k: v.shape for k, v in trainer.model.state_dict().items()}
    stage1_shapes = {k: v.shape for k, v in stage1.model.state_dict().items()}
    assert {k for k in shapes if shapes[k] != stage1_shapes[k]} == {"public_mlp.0.weight"}
    agent = trainer.agent_factory()()
    assert agent.name.endswith("-B1") and agent.wants_public_history is True
    assert not getattr(agent, "privileged", False)
    env = LexioEnv()
    observation = env.reset(3, seed=3)
    with pytest.raises(ValueError, match="public history"):
        agent.select_action(observation, env.legal_actions(), Random(0))
    action = agent.select_action(observation, env.legal_actions(), Random(0),
                                 public_history=env.public_history())
    assert action in env.legal_actions()


@pytest.mark.parametrize("cls", TRAINERS, ids=lambda c: c.__name__)
def test_b1_stores_the_features_seen_at_collection(tmp_path, cls, monkeypatch):
    seen = []

    class TracedEnv(LexioEnv):
        def legal_actions(self):
            observation = self.observe()
            if observation is not None:
                seen.append(b1_features(observation, self.public_history()))
            return super().legal_actions()

    monkeypatch.setattr(mc_q_module, "LexioEnv", TracedEnv)
    from lexio_rl.training import td as td_module
    monkeypatch.setattr(td_module, "LexioEnv", TracedEnv)
    trainer = make(cls, tmp_path, "b1", buffer_capacity=4096)
    trainer._play_round()
    stored = [item.public if cls is MonteCarloQTrainer else item.observation[1] for item in trainer.buffer]
    assert len(stored) == len(seen)
    # MC Q groups decisions by seat; compare the stored belief parts as a multiset.
    assert sorted(v[PUBLIC_DIM:].numpy().tobytes() for v in stored) == sorted(f.tobytes() for f in seen)
    if cls is not MonteCarloQTrainer:
        # Next-state inputs are the ones that seat saw at its next decision, not recomputed.
        firsts = {id(x.observation[1]) for x in trainer.buffer}
        nexts = [x.next_observation[1] for x in trainer.buffer if not x.done]
        assert nexts and all(id(n) in firsts for n in nexts)


@pytest.mark.parametrize("cls", TRAINERS, ids=lambda c: c.__name__)
def test_b1_resume_is_exact(tmp_path, cls):
    continuous = make(cls, tmp_path, "b1")
    continuous.train(3)
    continuous.save(tmp_path / "continuous")
    split = make(cls, tmp_path, "b1")
    split.train(1)
    split.save(tmp_path / "split")
    resumed = make(cls, tmp_path, "b1")
    resumed.load(tmp_path / "split")
    resumed.train(2)
    for a, b in zip(continuous.model.state_dict().values(), resumed.model.state_dict().values()):
        assert torch.equal(a, b)
    assert continuous.rng.getstate() == resumed.rng.getstate()


def test_b1_agent_is_evaluated_through_the_public_history_path(tmp_path):
    trainer = make(MonteCarloQTrainer, tmp_path, "b1")
    (metrics,) = evaluate(trainer.agent_factory(), [RandomAgent], tmp_path / "eval", num_deals=1)
    assert metrics.agent == "MC Q-B1" and metrics.rounds == 3


def test_b1_checkpoint_does_not_load_into_a_stage1_run(tmp_path):
    trainer = make(MonteCarloQTrainer, tmp_path, "b1")
    trainer.save(tmp_path / "b1")
    with pytest.raises(ValueError, match="options differ"):
        make(MonteCarloQTrainer, tmp_path).load(tmp_path / "b1")


def test_encoded_none_input_is_exactly_stage1():
    from lexio_rl.training.belief_input import NO_BELIEF
    env = LexioEnv()
    observation = env.reset(3, seed=1)
    hand, public = NO_BELIEF.encode_env(observation, env)
    ref_hand, ref_public = encode_observation(observation)
    assert torch.equal(hand, ref_hand) and torch.equal(public, ref_public)
