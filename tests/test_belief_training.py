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


REFERENCE = "S2-Oracle-ref-s1"
B2_OPTIONS = {"belief_learning_rate": 1e-3, "belief_batch_size": 8, "belief_buffer_capacity": 512}


def oracle_reference_checkpoint(tmp_path):
    """An (untrained) Oracle-level MC Q final checkpoint standing in for S2-Oracle seed 1."""
    folder = tmp_path / "reference-final"
    if not folder.exists():
        base = small_context(tmp_path)
        options = dict(base.options, belief_level="oracle", oracle_reference=REFERENCE)
        MonteCarloQTrainer(replace(base, run_id=REFERENCE, options=options)).save(folder)
    return folder


def context(tmp_path, level=None, **extra):
    """Stage-2 levels name the Oracle reference; it is a dependency unless the run is that Oracle."""
    base = small_context(tmp_path)
    options = dict(base.options, **extra)
    dependencies = {}
    if level is not None:
        options["belief_level"] = level
        if level in ("b1", "b2"):
            options.setdefault("belief_selfplay_deals", 1)
        if level == "b2":
            for key, value in B2_OPTIONS.items():
                options.setdefault(key, value)
        if level != "none" and "oracle_reference" not in extra:
            if level == "oracle":
                options["oracle_reference"] = base.run_id
            else:
                options["oracle_reference"] = REFERENCE
                dependencies[REFERENCE] = oracle_reference_checkpoint(tmp_path)
    return replace(base, options=options, dependency_checkpoints=dependencies)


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


# ---------------------------------------------------------------- Oracle (Spec 5-3)


@pytest.mark.parametrize("cls", TRAINERS, ids=lambda c: c.__name__)
def test_oracle_reads_actual_hands_and_is_privileged(tmp_path, cls, monkeypatch):
    from lexio_rl.belief import ORACLE_DIM, oracle_features

    trainer = make(cls, tmp_path, "oracle", buffer_capacity=4096)
    assert trainer.model.public_mlp[0].in_features == PUBLIC_DIM + ORACLE_DIM == 621
    agent = trainer.agent_factory()()
    assert agent.name.endswith("-Oracle") and agent.privileged is True
    assert not getattr(agent, "wants_public_history", False)
    env = LexioEnv()
    observation = env.reset(3, seed=4)
    with pytest.raises(ValueError, match="actual hands"):
        agent.select_action(observation, env.legal_actions(), Random(0))
    assert agent.select_action(observation, env.legal_actions(), Random(0),
                               true_hands=env.true_hands()) in env.legal_actions()

    seen = []

    class TracedEnv(LexioEnv):
        def legal_actions(self):
            observation = self.observe()
            if observation is not None:
                seen.append(oracle_features(observation, self.true_hands()))
            return super().legal_actions()

    from lexio_rl.training import td as td_module
    monkeypatch.setattr(mc_q_module, "LexioEnv", TracedEnv)
    monkeypatch.setattr(td_module, "LexioEnv", TracedEnv)
    trainer._play_round()
    stored = [item.public if cls is MonteCarloQTrainer else item.observation[1] for item in trainer.buffer]
    assert sorted(v[PUBLIC_DIM:].numpy().tobytes() for v in stored) == sorted(f.tobytes() for f in seen)


def test_stage2_levels_require_a_valid_oracle_reference(tmp_path):
    base = small_context(tmp_path)
    base = replace(base, options=dict(base.options, belief_selfplay_deals=1))
    with pytest.raises(ValueError, match="oracle_reference"):
        MonteCarloQTrainer(replace(base, options=dict(base.options, belief_level="b1")))
    with pytest.raises(ValueError, match="Only the Oracle run"):
        MonteCarloQTrainer(replace(base, options=dict(
            base.options, belief_level="b1", oracle_reference=base.run_id)))
    with pytest.raises(ValueError, match="depends_on"):
        MonteCarloQTrainer(replace(base, options=dict(
            base.options, belief_level="b1", oracle_reference="S2-Oracle-x-s1")))
    stage1 = small_context(tmp_path)
    with pytest.raises(ValueError, match="only for runs with a belief level"):
        MonteCarloQTrainer(replace(stage1, options=dict(stage1.options, oracle_reference="S2-Oracle-x-s1")))
    with pytest.raises(ValueError, match="only for belief levels b1, b2 and b3"):
        MonteCarloQTrainer(replace(stage1, options=dict(stage1.options, belief_selfplay_deals=1)))
    with pytest.raises(ValueError, match="belief_selfplay_deals"):
        MonteCarloQTrainer(replace(stage1, options=dict(
            stage1.options, belief_level="b1", oracle_reference="S2-Oracle-x-s1")))
    b1_checkpoint = tmp_path / "b1-final"
    make(MonteCarloQTrainer, tmp_path, "b1").save(b1_checkpoint)
    with pytest.raises(ValueError, match="not an Oracle-level checkpoint"):
        MonteCarloQTrainer(replace(base, options=dict(
            base.options, belief_level="b1", oracle_reference="B1-run"),
            dependency_checkpoints={"B1-run": b1_checkpoint}))


def test_stage1_trainers_have_no_final_evaluation_hook(tmp_path):
    assert make(MonteCarloQTrainer, tmp_path).final_evaluation_hook() is None


def run_hook(trainer, folder, opponents=(RandomAgent,)):
    hook = trainer.final_evaluation_hook()
    evaluate(trainer.agent_factory(), list(opponents), folder, num_deals=2, observer=hook.observe)
    hook.write(folder)
    assert hook.result_files[0] == "phase.csv"
    import csv
    with (folder / "phase.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_oracle_seed1_agrees_with_itself(tmp_path):
    rows = run_hook(make(MonteCarloQTrainer, tmp_path, "oracle"), tmp_path / "eval")
    active = [row for row in rows if int(row["decisions"])]
    assert len(rows) == 40 and active
    assert all(row["agent"] == "MC Q-Oracle" and float(row["oracle_agreement"]) == 1.0 for row in active)


def test_b1_agreement_uses_the_reference_argmax(tmp_path):
    from lexio_rl.training.stage2 import load_oracle_reference

    trainer = make(MonteCarloQTrainer, tmp_path, "b1")
    reference = load_oracle_reference(oracle_reference_checkpoint(tmp_path), torch.device("cpu"))
    records = []
    hook = trainer.final_evaluation_hook()

    def both(record):
        records.append(record)
        hook.observe(record)

    evaluate(trainer.agent_factory(), [RandomAgent], tmp_path / "eval", num_deals=2, observer=both)
    hook.write(tmp_path / "eval")
    import csv
    with (tmp_path / "eval" / "phase.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    agree = sum(record.action == reference(record) for record in records)
    total_agree = sum(float(r["oracle_agreement"]) * int(r["decisions"]) for r in rows if int(r["decisions"]))
    assert sum(int(r["decisions"]) for r in rows) == len(records)
    assert total_agree == pytest.approx(agree)
