"""Spec 5-7 (#47): belief levels on the PPO trainer through the shared input path."""
import json
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from lexio_rl.agents import SmartAgent
from lexio_rl.belief import B1_DIM, ORACLE_DIM
from lexio_rl.evaluation import evaluate
from lexio_rl.training.b2 import B2_DIM
from lexio_rl.training.network import PUBLIC_DIM
from lexio_rl.training.ppo import (
    CHECKPOINT_FILE, PPOAgent, PPOArgmaxAgent, PPOSampleEvaluator, PPOTrainer, check_options,
    legal_logits_and_values,
)
from lexio_rl.training.stage2 import load_oracle_reference
from test_ppo_trainer import ppo_context, snapshot
from test_sarsa import equal_nested
from test_stage2_run_id import ROOT, csv_rows, interrupted_then_resumed

REFERENCE = "S2-PPO-Oracle-ref-s1"
B2_OPTIONS = {"belief_learning_rate": 1e-3, "belief_batch_size": 8, "belief_buffer_capacity": 512}
DIMS = {"b1": B1_DIM, "b2": B2_DIM, "oracle": ORACLE_DIM}


def oracle_checkpoint(tmp_path):
    folder = tmp_path / "reference-final"
    if not folder.exists():
        context = ppo_context(tmp_path / "ref", belief_level="oracle", oracle_reference=REFERENCE)
        PPOTrainer(replace(context, run_id=REFERENCE)).save(folder)
    return folder


def context(tmp_path, level, **extra):
    options = {"belief_level": level, **extra}
    dependencies = {}
    if level in ("b1", "b2"):
        options.setdefault("belief_selfplay_deals", 1)
        options.setdefault("oracle_reference", REFERENCE)
        dependencies[REFERENCE] = oracle_checkpoint(tmp_path)
    if level == "b2":
        options = {**B2_OPTIONS, **options}
    if level == "oracle":
        options.setdefault("oracle_reference", "ppo-test")      # the run itself (seed 1)
    base = ppo_context(tmp_path, **options)
    return replace(base, dependency_checkpoints=dependencies)


def test_explicit_none_is_stage1_and_loads_a_stage1_checkpoint(tmp_path):
    stage1 = PPOTrainer(ppo_context(tmp_path / "a"))
    stage1.train(3)
    none = PPOTrainer(ppo_context(tmp_path / "b", belief_level="none"))
    none.train(3)
    expected = snapshot(stage1, tmp_path / "stage1")
    got = snapshot(none, tmp_path / "none")
    assert got.pop("options")["belief_level"] == "none"
    expected.pop("options")
    equal_nested(expected, got)
    loaded = PPOTrainer(ppo_context(tmp_path / "c", belief_level="none"))
    loaded.load(tmp_path / "stage1")
    assert loaded.agent_factory()().name == "PPO-argmax"
    assert loaded.final_evaluation_hook() is None and PPOTrainer.final_result_files({}) == ()


@pytest.mark.parametrize("options, message", [
    ({"belief_level": "b4"}, "belief_level"),
    ({"belief_level": "b3", "belief_selfplay_deals": 1, "belief_learning_rate": 1e-3, "belief_batch_size": 4,
      "belief_buffer_capacity": 64}, "vae_learning_rate"),
    ({"vae_kl_weight": 1.0}, "only for belief level b3"),
    ({"belief_level": "b1"}, "belief_selfplay_deals"),
    ({"belief_level": "oracle", "belief_selfplay_deals": 1}, "only for belief levels"),
    ({"belief_level": "b2", "belief_selfplay_deals": 1}, "belief_learning_rate"),
    ({"belief_typo": 1}, "Unknown"),
])
def test_bad_belief_options_are_rejected_before_running(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        check_options({**ppo_context(tmp_path).options, **options})


@pytest.mark.parametrize("level", ["b1", "b2", "oracle"])
def test_level_widens_the_public_mlp_and_log_pi_old_matches_the_stored_input(tmp_path, level):
    trainer = PPOTrainer(context(tmp_path, level))
    assert trainer.model.public_mlp[0].in_features == PUBLIC_DIM + DIMS[level]
    trainer.train(1)                                  # one of two rollout rounds: no update yet
    pending = trainer.pending
    assert all(d.state[1].numel() == PUBLIC_DIM + DIMS[level] for d in pending)
    with torch.no_grad():
        logits, _, _ = legal_logits_and_values(trainer.model, [d.state for d in pending],
                                               [d.legal for d in pending])
        recomputed = torch.log_softmax(logits, -1).gather(
            1, torch.tensor([[d.chosen] for d in pending])).squeeze(1)
    assert torch.allclose(torch.tensor([d.old_log_prob for d in pending]), recomputed, atol=1e-5)


def test_b2_stored_inputs_stay_as_sampled_while_the_classifier_trains(tmp_path):
    trainer = PPOTrainer(context(tmp_path, "b2"))
    trainer.train(1)
    stored = [d.state[1].clone() for d in trainer.pending]
    assert any(state[PUBLIC_DIM + B1_DIM:].abs().sum() > 0 for state in stored)    # classifier part used
    decisions = len(trainer.pending)
    trainer.train(1)                                  # update: policy and classifier both step
    assert trainer.updates_done == 1
    assert trainer.b2.updates == trainer.optimizer_steps > 0       # one classifier step per policy step
    assert len(trainer.b2.buffer) >= decisions                    # every seat's decision collected


def test_b2_resume_mid_rollout_is_exact_including_the_classifier(tmp_path):
    straight = PPOTrainer(context(tmp_path / "a", "b2"))
    straight.train(5)
    expected = snapshot(straight, tmp_path / "a-final")
    first = PPOTrainer(context(tmp_path / "b", "b2"))
    first.train(3)
    assert first.pending_rounds == 1
    first.save(tmp_path / "b-mid")
    resumed = PPOTrainer(context(tmp_path / "b", "b2"))
    resumed.load(tmp_path / "b-mid")
    resumed.train(2)
    got = snapshot(resumed, tmp_path / "b-final")
    assert got["b2"]["updates"] > 0
    equal_nested(expected, got)


def test_oracle_sampling_and_argmax_agents_use_the_privileged_path(tmp_path):
    trainer = PPOTrainer(context(tmp_path, "oracle"))
    trainer.train(2)
    argmax, sampler = trainer.agent_factory()(), PPOAgent(trainer.model, trainer.belief)
    assert isinstance(argmax, PPOArgmaxAgent) and argmax.name == "PPO-argmax-Oracle"
    assert sampler.name == "PPO-Oracle"
    assert argmax.privileged and sampler.privileged
    for agent in (lambda: argmax, lambda: sampler):
        metrics = evaluate(agent, [SmartAgent], tmp_path / "eval", num_players=3, num_deals=1)
        assert metrics[0].rounds == 3
    # A PPO Oracle checkpoint can be the Oracle agreement reference (argmax, D-101).
    trainer.save(tmp_path / "final")
    reference = load_oracle_reference(tmp_path / "final", torch.device("cpu"))
    for name, tensor in trainer.model.state_dict().items():
        assert torch.equal(tensor, reference.model.state_dict()[name])


@pytest.mark.parametrize("level", ["b1", "b2", "oracle"])
def test_sample_evaluator_rebuilds_the_level_input(tmp_path, level):
    trainer = PPOTrainer(context(tmp_path, level))
    trainer.train(2)
    trainer.save(tmp_path / "final")
    evaluator = PPOSampleEvaluator(replace(ppo_context(tmp_path, total_rounds=0), options={},
                                           dependency_checkpoints={"run": tmp_path / "final"}))
    direct = evaluate(lambda: PPOAgent(trainer.model, trainer.belief), [SmartAgent], tmp_path / "a",
                      num_players=3, num_deals=1)
    loaded = evaluate(evaluator.agent_factory(), [SmartAgent], tmp_path / "b", num_players=3, num_deals=1)
    assert loaded[0].agent == f"PPO-{ {'b1': 'B1', 'b2': 'B2', 'oracle': 'Oracle'}[level]}"
    assert loaded[0].mean_score == direct[0].mean_score


def small_ppo_base() -> str:
    config = (ROOT / "configs/ppo-smoke.toml").read_text(encoding="utf-8")
    config = config.replace("model_dim = 256", "model_dim = 32")
    config = config.replace("[quick]\ntotal_rounds = 2\neval_interval = 1",
                            "[quick]\ntotal_rounds = 4\neval_interval = 2")
    assert "model_dim = 32" in config and "total_rounds = 4" in config
    return config


def test_ppo_stage2_quick_runs_write_phase_and_belief_and_b2_resumes_exactly(repo, monkeypatch):
    oracle_id = "SMOKE-s2-ppo-oracle-smoke-s1"
    repo.write("configs/ppo-smoke.toml", small_ppo_base())
    for name in ("s2-ppo-oracle-smoke", "s2-ppo-b1-smoke", "s2-ppo-b2-smoke"):
        repo.write(f"configs/{name}.toml", (ROOT / f"configs/{name}.toml").read_text(encoding="utf-8"))
    repo.write("configs/s2-ppo-b2-resumed.toml", (ROOT / "configs/s2-ppo-b2-smoke.toml").read_text(encoding="utf-8"))
    b1_id, b2_id, resume_id = "SMOKE-s2-ppo-b1-smoke-s0", "SMOKE-s2-ppo-b2-smoke-s0", "SMOKE-s2-ppo-b2-resumed-s0"
    repo.write_runs([
        (oracle_id, "SMOKE", "s2-ppo-oracle-smoke", 1, "", ""),
        (b1_id, "SMOKE", "s2-ppo-b1-smoke", 0, "", oracle_id),
        (b2_id, "SMOKE", "s2-ppo-b2-smoke", 0, "", oracle_id),
        (resume_id, "SMOKE", "s2-ppo-b2-resumed", 0, "", oracle_id),
    ])
    for run_id in (oracle_id, b1_id):
        code, _, err = repo.cli("run", run_id, "--quick")
        assert code == 0, err
    quick = interrupted_then_resumed(repo, monkeypatch, b2_id, resume_id, "ppo", PPOTrainer)

    oracle_phase = csv_rows(quick / oracle_id / "phase.csv")
    assert {row["agent"] for row in oracle_phase} == {"PPO-argmax-Oracle"}
    assert all(float(row["oracle_agreement"]) == 1.0 for row in oracle_phase if int(row["decisions"]))
    for run_id, label, sources in ((b1_id, "B1", {"b1_baseline"}),
                                   (b2_id, "B2", {"b1_baseline", "b2_classifier"})):
        assert {row["agent"] for row in csv_rows(quick / run_id / "eval.csv")} == {f"PPO-argmax-{label}"}
        assert len(csv_rows(quick / run_id / "phase.csv")) == 3 * 40
        belief = csv_rows(quick / run_id / "belief.csv")
        assert {row["source"] for row in belief} == sources
        assert {row["context"] for row in belief} == {"selfplay", "smart"}
        assert (quick / run_id / "ppo_stats.csv").is_file()
    snapshots = [torch.load(quick / "checkpoints" / run_id / "final" / CHECKPOINT_FILE, weights_only=True)
                 for run_id in (b2_id, resume_id)]
    for item in snapshots:
        item.pop("options")              # the two configs differ only by name
    equal_nested(*snapshots)
    for name in ("curve.csv", "phase.csv", "belief.csv"):
        assert csv_rows(quick / resume_id / name) == csv_rows(quick / b2_id / name)
    scores = [[{k: v for k, v in row.items() if k != "decision_time_seconds"}
               for row in csv_rows(quick / run_id / "eval.csv")] for run_id in (b2_id, resume_id)]
    assert scores[0] == scores[1]
    meta = json.loads((quick / resume_id / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "finished" and meta["config"]["trainer_options"]["belief_level"] == "b2"


def test_s2_b0_probes_a_frozen_ppo_b0_and_reevaluates_it_unchanged(tmp_path, monkeypatch):
    """B0 = PPO (D-105): S2-B0 re-evaluation equals the stage-1 PPO evaluation bit for bit."""
    from lexio_rl import evaluation
    from lexio_rl.agents import RandomAgent
    from lexio_rl.training.b0_probe import B0ProbeTrainer
    from test_b0_probe import B0_RUN, folder_hashes, probe_context

    monkeypatch.setattr(evaluation, "perf_counter_ns", lambda: 0)
    stage1 = PPOTrainer(replace(ppo_context(tmp_path / "s1"), run_id=B0_RUN))
    stage1.train(2)
    stage1.save(tmp_path / "b0-final")
    before = folder_hashes(tmp_path / "b0-final")
    evaluate(stage1.agent_factory(), [RandomAgent, SmartAgent], tmp_path / "stage1", num_deals=2)
    probe = B0ProbeTrainer(probe_context(tmp_path, tmp_path / "b0-final"))
    probe.train(1)
    assert probe.updates_done == 2 and probe.agent_factory()().name == "PPO-argmax"
    evaluate(probe.agent_factory(), [RandomAgent, SmartAgent], tmp_path / "s2b0", num_deals=2,
             observer=probe.final_evaluation_hook().observe)
    for name in ("eval.csv", "eval_deals.csv.gz"):
        assert (tmp_path / "stage1" / name).read_bytes() == (tmp_path / "s2b0" / name).read_bytes()
    assert folder_hashes(tmp_path / "b0-final") == before
