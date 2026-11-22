"""Spec 4 MC Q target and integration checks (real LexioEnv, Spec 3 protocol)."""
from pathlib import Path
from random import Random

import pytest

torch = pytest.importorskip("torch")

from lexio_rl import LexioEnv
from lexio_rl.experiments.interfaces import TrainingContext
from lexio_rl.experiments.recorder import NullRecorder
from lexio_rl.training.mc_q import MonteCarloQTrainer, mc_targets
from lexio_rl.training.network import (
    ACTION_DIM, PUBLIC_DIM, LexioActionScorer, encode_action, encode_observation,
)


def small_context(tmp_path: Path, *, seed: int = 7, total_rounds: int | None = 10) -> TrainingContext:
    return TrainingContext(
        run_id="mc-q-test", seed=seed, num_players=3, device="cpu",
        options={
            "model_dim": 32, "attention_heads": 4, "batch_size": 4,
            "buffer_capacity": 64, "updates_per_round": 1,
            "learning_rate": 1e-4,
            "epsilon_start": 1.0, "epsilon_end": 0.05,
            "decay_fraction": 0.3,
        },
        recorder=NullRecorder(), log_dir=tmp_path, total_rounds=total_rounds,
    )


def test_action_observation_shapes():
    env = LexioEnv()
    obs = env.reset(3, seed=7)
    hand, public = encode_observation(obs)
    assert hand.numel() == 12
    assert public.numel() == PUBLIC_DIM == 381
    actions = env.legal_actions()
    encoded = [encode_action(a) for a in actions]
    assert encoded[0].numel() == ACTION_DIM == 85
    model = LexioActionScorer(dim=32)
    scores = model.score_actions((hand, public), encoded)
    assert scores.numel() == len(actions)
    assert torch.isfinite(scores).all()


def test_mc_targets_are_per_seat_terminal_rewards():
    sample = (torch.tensor([1]), torch.zeros(PUBLIC_DIM), torch.zeros(ACTION_DIM))
    trajectories = [[sample] * 3, [sample], [sample] * 2]
    data = mc_targets(trajectories, (0.2, -0.1, -0.1))
    assert [item.target for item in data] == [0.2] * 3 + [-0.1] * 3


def test_selfplay_buffer_update_and_greedy_evaluation(tmp_path):
    trainer = MonteCarloQTrainer(small_context(tmp_path))
    stats = trainer.train(1)
    assert trainer.rounds_trained == 1
    assert len(trainer.buffer) > 0
    assert all(-1 <= item.target <= 1 for item in trainer.buffer)
    assert stats["mc_q_updates"] == 1
    assert stats["mc_q_loss"] >= 0
    env = LexioEnv()
    obs = env.reset(3, seed=9)
    factory = trainer.agent_factory()
    assert factory() is not factory()
    assert factory().select_action(obs, env.legal_actions(), Random(5)) in env.legal_actions()


def test_checkpoint_restores_weights_buffer_and_rng(tmp_path):
    context = small_context(tmp_path)
    old = MonteCarloQTrainer(context)
    old.train(1)
    old.save(tmp_path)
    resumed = MonteCarloQTrainer(context)
    resumed.load(tmp_path)
    assert resumed.rounds_trained == old.rounds_trained
    assert resumed.updates_done == old.updates_done
    assert resumed.rng.getstate() == old.rng.getstate()
    assert len(resumed.buffer) == len(old.buffer)
    assert [x.target for x in resumed.buffer] == [x.target for x in old.buffer]
    for key, weight in old.model.state_dict().items():
        assert torch.equal(weight, resumed.model.state_dict()[key])
    old_stats = old.train(1)
    resumed_stats = resumed.train(1)
    assert old_stats["mc_q_loss"] == pytest.approx(resumed_stats["mc_q_loss"], abs=1e-6)


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path):
    """A two-round uninterrupted run must match a 1+1 resumed run on CPU."""
    context = small_context(tmp_path, seed=17)
    continuous = MonteCarloQTrainer(context)
    continuous.train(2)

    first_chunk = MonteCarloQTrainer(context)
    first_chunk.train(1)
    directory = tmp_path / "resume-checkpoint"
    first_chunk.save(directory)
    restarted = MonteCarloQTrainer(context)
    restarted.load(directory)
    restarted.train(1)

    assert restarted.rounds_trained == continuous.rounds_trained == 2
    assert restarted.updates_done == continuous.updates_done
    assert restarted.rng.getstate() == continuous.rng.getstate()
    assert len(restarted.buffer) == len(continuous.buffer)
    assert [item.target for item in restarted.buffer] == [
        item.target for item in continuous.buffer
    ]
    for key, weight in continuous.model.state_dict().items():
        assert torch.allclose(weight, restarted.model.state_dict()[key], atol=1e-7, rtol=0), key


def test_evaluation_harness_with_real_frozen_smart(tmp_path):
    """Unlike a fake evaluator, this actually plays seat-rotated games."""
    from lexio_rl.agents import SmartAgent
    from lexio_rl.evaluation import evaluate

    trainer = MonteCarloQTrainer(small_context(tmp_path, seed=3))
    trainer.train(1)
    metrics = evaluate(
        trainer.agent_factory(), [SmartAgent], tmp_path / "evaluation",
        num_players=3, num_deals=2,
    )
    assert len(metrics) == 1
    assert metrics[0].opponent == "Smart"
    assert metrics[0].rounds == 6
    assert (tmp_path / "evaluation" / "eval.csv").is_file()
    assert (tmp_path / "evaluation" / "eval_deals.csv.gz").is_file()


def test_missing_trainer_options_are_rejected(tmp_path):
    """Research settings must come from config, never implicit code defaults."""
    from dataclasses import replace

    context = small_context(tmp_path)
    incomplete = replace(context, options={"model_dim": 32})
    with pytest.raises(ValueError, match="explicit"):
        MonteCarloQTrainer(incomplete)


def test_epsilon_decays_over_fraction_of_the_runs_total_rounds(tmp_path):
    """Spec 4: "1.0 -> 0.05, 학습의 30% 동안 선형 감소" of *this run's* training length."""
    trainer = MonteCarloQTrainer(small_context(tmp_path, total_rounds=10))
    assert trainer.epsilon == pytest.approx(1.0)
    trainer.rounds_trained = 1  # 1 / (10 * 0.3) of the decay window
    assert trainer.epsilon == pytest.approx(1.0 + (0.05 - 1.0) / 3)
    trainer.rounds_trained = 3
    assert trainer.epsilon == pytest.approx(0.05)
    trainer.rounds_trained = 10
    assert trainer.epsilon == pytest.approx(0.05)
    longer = MonteCarloQTrainer(small_context(tmp_path, total_rounds=100))
    longer.rounds_trained = 3
    assert longer.epsilon == pytest.approx(1.0 + (0.05 - 1.0) * 0.1)


def test_fixed_epsilon_and_evaluation_only_runs(tmp_path):
    from dataclasses import replace

    context = small_context(tmp_path, total_rounds=0)
    fixed = replace(context, options={**context.options, "epsilon_start": 0.01, "epsilon_end": 0.01})
    trainer = MonteCarloQTrainer(fixed)
    assert trainer.epsilon == pytest.approx(0.01)  # V5: 0.01 fixed; 0 rounds is evaluation only


def test_planned_length_comes_from_the_run_not_a_separate_option(tmp_path):
    from dataclasses import replace

    with pytest.raises(ValueError, match="total_rounds"):
        MonteCarloQTrainer(small_context(tmp_path, total_rounds=None))
    context = small_context(tmp_path)
    stale = replace(context, options={**context.options, "planned_rounds": 100})
    with pytest.raises(ValueError, match="planned_rounds"):
        MonteCarloQTrainer(stale)


def test_checkpoint_rejects_a_changed_training_length(tmp_path):
    """The epsilon schedule depends on total_rounds, so resuming under another length must fail."""
    trainer = MonteCarloQTrainer(small_context(tmp_path, total_rounds=10))
    trainer.train(1)
    trainer.save(tmp_path)
    assert torch.load(tmp_path / "mc_q.pt", weights_only=True)["total_rounds"] == 10
    with pytest.raises(ValueError, match="total_rounds"):
        MonteCarloQTrainer(small_context(tmp_path, total_rounds=20)).load(tmp_path)
    MonteCarloQTrainer(small_context(tmp_path, total_rounds=10)).load(tmp_path)
