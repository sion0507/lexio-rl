"""Spec 5-5 (#45): B0 probing on the frozen stage-1 policy and the S2-B0 re-evaluation."""
import csv
import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from lexio_rl import evaluation
from lexio_rl.agents import RandomAgent, SmartAgent
from lexio_rl.evaluation import evaluate
from lexio_rl.training.b0_probe import B0ProbeTrainer, check_options
from lexio_rl.training.mc_q import MonteCarloQTrainer
from lexio_rl.training.q_learning import QLearningTrainer
from lexio_rl.training.sarsa import SarsaTrainer
from test_belief_training import REFERENCE, oracle_reference_checkpoint
from test_mc_q import small_context
from test_mc_q_run_id import equal_nested

B0_RUN = "S1-MC-test-s200"
PROBE_OPTIONS = {
    "oracle_reference": REFERENCE, "belief_selfplay_deals": 1, "probe_learning_rate": 1e-2,
    "probe_batch_size": 16, "probe_buffer_capacity": 512, "probe_updates_per_round": 2,
}


def stage1_checkpoint(tmp_path, cls=MonteCarloQTrainer, rounds=2, **extra):
    folder = tmp_path / f"b0-final-{cls.__name__}"
    if not folder.exists():
        base = small_context(tmp_path)
        trainer = cls(replace(base, run_id=B0_RUN, options=dict(base.options, **extra)))
        trainer.train(rounds)
        trainer.save(folder)
    return folder


def probe_context(tmp_path, b0_folder=None, total_rounds=3, **options):
    base = small_context(tmp_path, total_rounds=total_rounds)
    return replace(
        base, run_id="S2-B0-test-s200", options={**PROBE_OPTIONS, **options},
        dependency_checkpoints={
            B0_RUN: b0_folder or stage1_checkpoint(tmp_path),
            REFERENCE: oracle_reference_checkpoint(tmp_path),
        },
    )


def folder_hashes(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def test_options_are_checked_exactly():
    check_options(PROBE_OPTIONS)
    with pytest.raises(ValueError, match="missing probe_batch_size"):
        check_options({k: v for k, v in PROBE_OPTIONS.items() if k != "probe_batch_size"})
    with pytest.raises(ValueError, match="unknown model_dim"):
        check_options({**PROBE_OPTIONS, "model_dim": 32})
    with pytest.raises(ValueError, match="Invalid"):
        check_options({**PROBE_OPTIONS, "probe_updates_per_round": 0})


def test_dependencies_must_be_the_b0_run_and_the_oracle_reference(tmp_path):
    context = probe_context(tmp_path)
    with pytest.raises(ValueError, match="exactly two runs"):
        B0ProbeTrainer(replace(context, dependency_checkpoints={REFERENCE: oracle_reference_checkpoint(tmp_path)}))
    with pytest.raises(ValueError, match="exactly two runs"):
        B0ProbeTrainer(replace(context, dependency_checkpoints={B0_RUN: stage1_checkpoint(tmp_path)}))
    # A belief-level checkpoint is not a B0 policy.
    with pytest.raises(ValueError, match="B0 must be a stage-1 run"):
        B0ProbeTrainer(replace(context, dependency_checkpoints={
            B0_RUN: oracle_reference_checkpoint(tmp_path), REFERENCE: oracle_reference_checkpoint(tmp_path)}))


def test_probing_leaves_the_b0_policy_and_its_folder_unchanged(tmp_path):
    b0_folder = stage1_checkpoint(tmp_path)
    before = folder_hashes(b0_folder)
    trainer = B0ProbeTrainer(probe_context(tmp_path, b0_folder))
    weights = {k: v.clone() for k, v in trainer.policy.state_dict().items()}
    stats = trainer.train(2)
    assert stats["probe_updates"] == 4 and len(trainer.buffer) == stats["probe_decisions_per_round"] * 2
    assert all(torch.equal(weights[k], v) for k, v in trainer.policy.state_dict().items())
    assert all(p.grad is None for p in trainer.policy.parameters())
    trainer.save(tmp_path / "probe-ckpt")
    assert folder_hashes(b0_folder) == before


def test_probe_probabilities_are_masked_like_b2(tmp_path):
    from lexio_rl import LexioEnv
    from lexio_rl.belief import unseen_tiles

    trainer = B0ProbeTrainer(probe_context(tmp_path))
    trainer.train(1)
    env = LexioEnv()
    observation = env.reset(3, seed=9)
    probabilities = trainer.probabilities(observation, env.public_history())
    u = unseen_tiles(observation).astype(bool)
    assert probabilities.shape == (60, 4)
    assert (probabilities[~u] == 0).all() and (probabilities[:, 2:] == 0).all()
    assert probabilities[u].sum(axis=1) == pytest.approx(1.0)


@pytest.mark.parametrize("cls,extra", [(MonteCarloQTrainer, {}), (SarsaTrainer, {"target_update_interval": 2}),
                                       (QLearningTrainer, {"target_update_interval": 2})],
                         ids=["mc_q", "sarsa", "q_learning"])
def test_reevaluation_equals_the_stage1_evaluation(tmp_path, monkeypatch, cls, extra):
    monkeypatch.setattr(evaluation, "perf_counter_ns", lambda: 0)
    b0_folder = stage1_checkpoint(tmp_path, cls, **extra)
    base = small_context(tmp_path)
    stage1 = cls(replace(base, run_id=B0_RUN, options=dict(base.options, **extra)))
    stage1.load(b0_folder)
    evaluate(stage1.agent_factory(), [RandomAgent, SmartAgent], tmp_path / "stage1", num_deals=2)
    probe = B0ProbeTrainer(probe_context(tmp_path, b0_folder))
    probe.train(1)
    evaluate(probe.agent_factory(), [RandomAgent, SmartAgent], tmp_path / "s2b0", num_deals=2,
             observer=probe.final_evaluation_hook().observe)
    for name in ("eval.csv", "eval_deals.csv.gz"):
        assert (tmp_path / "stage1" / name).read_bytes() == (tmp_path / "s2b0" / name).read_bytes()


def test_resume_is_exact_including_probe_state(tmp_path):
    continuous = B0ProbeTrainer(probe_context(tmp_path))
    continuous.train(3)
    continuous.save(tmp_path / "continuous")
    split = B0ProbeTrainer(probe_context(tmp_path))
    split.train(1)
    split.save(tmp_path / "split")
    resumed = B0ProbeTrainer(probe_context(tmp_path))
    resumed.load(tmp_path / "split")
    resumed.train(2)
    resumed.save(tmp_path / "resumed")
    snapshots = [torch.load(tmp_path / folder / "b0_probe.pt", weights_only=True)
                 for folder in ("continuous", "resumed")]
    equal_nested(*snapshots)


def test_hook_writes_phase_and_probe_csv_with_belief_columns(tmp_path):
    from lexio_rl.belief_metrics import BELIEF_COLUMNS

    trainer = B0ProbeTrainer(probe_context(tmp_path))
    trainer.train(1)
    assert trainer.belief_accuracy() < 0 and trainer.belief_accuracy() is None
    hook = trainer.final_evaluation_hook()
    assert hook.result_files == ("phase.csv", "probe.csv") == B0ProbeTrainer.final_result_files({})
    evaluate(trainer.agent_factory(), [RandomAgent, SmartAgent], tmp_path / "eval", num_deals=1,
             observer=hook.observe)
    hook.write(tmp_path / "eval")
    with (tmp_path / "eval" / "probe.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    assert list(rows[0]) == list(BELIEF_COLUMNS)
    assert {r["source"] for r in rows} == {"b0_probe"} and {r["context"] for r in rows} == {"selfplay", "smart"}
    assert all(r["agent"] == "MC Q" for r in rows)
    assert len(rows) == 2 * 41
    assert not (tmp_path / "eval" / "belief.csv").exists()
