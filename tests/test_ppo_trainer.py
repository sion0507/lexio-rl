"""Spec 4-2 PPO (#28): trainer, checkpoints, agents and real Spec 2 evaluation."""
import math
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

torch = pytest.importorskip("torch")

from lexio_rl import LexioEnv
from lexio_rl.agents import GreedyAgent, RandomAgent, SmartAgent
from lexio_rl.evaluation import evaluate
from lexio_rl.experiments.interfaces import TrainingContext
from lexio_rl.experiments.recorder import NullRecorder
from lexio_rl.training.network import encode_action, encode_observation
from lexio_rl.training.ppo import (
    CHECKPOINT_FILE, PPOAgent, PPOArgmaxAgent, PPOSampleEvaluator, PPOTrainer,
)
from test_sarsa import equal_nested

OPTIONS = {
    "model_dim": 32, "attention_heads": 4, "learning_rate": 3e-4,
    "rounds_per_update": 2, "epochs": 2, "minibatch_size": 16,
    "clip_epsilon": 0.2, "gae_lambda": 0.95, "value_coef": 0.5,
    "entropy_coef": 0.01, "max_grad_norm": 0.5,
}


def ppo_context(path: Path, *, seed: int = 13, total_rounds: int = 5, **options) -> TrainingContext:
    return TrainingContext(
        run_id="ppo-test", seed=seed, num_players=3, device="cpu",
        options={**OPTIONS, **options}, recorder=NullRecorder(), log_dir=path,
        total_rounds=total_rounds,
    )


def snapshot(trainer: PPOTrainer, directory: Path) -> dict:
    trainer.save(directory)
    return torch.load(directory / CHECKPOINT_FILE, weights_only=True)


# Explicit options only (no code defaults, no Q-method keys).

def test_missing_and_foreign_options_are_rejected(tmp_path):
    options = dict(OPTIONS)
    del options["entropy_coef"]
    with pytest.raises(ValueError, match="entropy_coef"):
        PPOTrainer(replace(ppo_context(tmp_path), options=options))
    with pytest.raises(ValueError, match="epsilon_start"):
        PPOTrainer(ppo_context(tmp_path, epsilon_start=1.0))
    with pytest.raises(ValueError, match="Invalid"):
        PPOTrainer(ppo_context(tmp_path, clip_epsilon=0.0))
    with pytest.raises(ValueError, match="total_rounds"):
        PPOTrainer(replace(ppo_context(tmp_path), total_rounds=None))


# Self-play records what the update needs (spec 04:101).

def test_self_play_records_every_seat_with_terminal_rewards(tmp_path):
    trainer = PPOTrainer(ppo_context(tmp_path))
    decisions = trainer._play_round()
    assert {d.seat for d in decisions} == {0, 1, 2}
    finals = [d for d in decisions if d.last]
    assert sorted(d.seat for d in finals) == [0, 1, 2]
    assert sum(d.reward for d in finals) == pytest.approx(0.0, abs=1e-12)    # pairwise settlement
    assert all(d.reward == 0.0 for d in decisions if not d.last)
    assert all(0 <= d.chosen < len(d.legal) for d in decisions)
    assert all(-1.0 <= d.reward <= 1.0 for d in decisions)                    # R/c (D-58)


def test_update_runs_epochs_over_minibatches_then_discards_the_rollout(tmp_path):
    trainer = PPOTrainer(ppo_context(tmp_path, rounds_per_update=2))
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    trainer.train(1)
    assert trainer.updates_done == 0 and trainer.pending_rounds == 1 and trainer.pending
    decisions_first = len(trainer.pending)
    stats = trainer.train(1)
    assert trainer.updates_done == 1 and trainer.pending == [] and trainer.pending_rounds == 0
    decisions = int(stats["ppo_decisions"])
    assert decisions > decisions_first
    assert trainer.optimizer_steps == 2 * math.ceil(decisions / 16)        # epochs x minibatches
    assert any(not torch.equal(before[k], v) for k, v in trainer.model.state_dict().items())
    for key in ("ppo_policy_loss", "ppo_value_loss", "ppo_entropy", "ppo_approx_kl",
                "ppo_clip_fraction", "ppo_explained_variance"):
        assert math.isfinite(stats[key])


def test_last_partial_rollout_is_trained_at_total_rounds(tmp_path):
    trainer = PPOTrainer(ppo_context(tmp_path, total_rounds=3, rounds_per_update=2))
    trainer.train(3)
    assert trainer.updates_done == 2 and trainer.pending == []
    with pytest.raises(ValueError, match="total_rounds"):
        trainer.train(1)


# Chunk-independent, bit-exact resume including a half-full rollout.

def test_resume_mid_rollout_is_bit_exact(tmp_path):
    straight = PPOTrainer(ppo_context(tmp_path / "a"))
    straight.train(5)
    expected = snapshot(straight, tmp_path / "a-final")

    first = PPOTrainer(ppo_context(tmp_path / "b"))
    first.train(3)                       # one update done, one round pending
    assert first.pending_rounds == 1
    first.save(tmp_path / "b-mid")
    resumed = PPOTrainer(ppo_context(tmp_path / "b"))
    resumed.load(tmp_path / "b-mid")
    assert resumed.pending_rounds == 1 and len(resumed.pending) == len(first.pending)
    resumed.train(1)
    resumed.train(1)
    equal_nested(expected, snapshot(resumed, tmp_path / "b-final"))


def test_checkpoint_mismatches_are_rejected(tmp_path):
    trainer = PPOTrainer(ppo_context(tmp_path))
    trainer.train(1)
    trainer.save(tmp_path / "ckpt")
    assert not list((tmp_path / "ckpt").glob("*.tmp"))       # atomic save leaves no temp file
    with pytest.raises(ValueError, match="configuration"):
        PPOTrainer(ppo_context(tmp_path, entropy_coef=0.05)).load(tmp_path / "ckpt")
    with pytest.raises(ValueError, match="total_rounds"):
        PPOTrainer(ppo_context(tmp_path, total_rounds=6)).load(tmp_path / "ckpt")
    data = torch.load(tmp_path / "ckpt" / CHECKPOINT_FILE, weights_only=True)
    data["algorithm"] = "sarsa.pt"
    torch.save(data, tmp_path / "ckpt" / CHECKPOINT_FILE)
    with pytest.raises(ValueError, match="algorithm"):
        PPOTrainer(ppo_context(tmp_path)).load(tmp_path / "ckpt")


def test_nonfinite_scores_are_rejected(tmp_path, monkeypatch):
    trainer = PPOTrainer(ppo_context(tmp_path))
    env = LexioEnv()
    obs = env.reset(3, seed=7)
    monkeypatch.setattr(trainer.model, "score_actions",
                        lambda state, actions: torch.full((len(actions),), float("nan")))
    with pytest.raises(FloatingPointError):
        PPOAgent(trainer.model).select_action(obs, env.legal_actions(), Random(0))
    with pytest.raises(FloatingPointError):
        PPOArgmaxAgent(trainer.model).select_action(obs, env.legal_actions(), Random(0))
    with pytest.raises(FloatingPointError):
        trainer._play_round()


# Evaluation agents: argmax is the main result, sampling the secondary one (D-89).

def test_agents_choose_legal_actions_and_only_sampling_uses_the_rng(tmp_path):
    trainer = PPOTrainer(ppo_context(tmp_path))
    env = LexioEnv()
    obs = env.reset(3, seed=3)
    legal = env.legal_actions()
    sampler, greedy = PPOAgent(trainer.model), PPOArgmaxAgent(trainer.model)
    assert sampler.select_action(obs, legal, Random(5)) == sampler.select_action(obs, legal, Random(5))
    rng = Random(1)
    state = rng.getstate()
    choice = greedy.select_action(obs, legal, rng)
    assert rng.getstate() == state and choice in legal
    with torch.no_grad():
        scores = trainer.model.score_actions(encode_observation(obs),
                                             [encode_action(a) for a in legal])
    assert choice == legal[int(scores.argmax())]
    assert sampler.name == "PPO" and greedy.name == "PPO-argmax"


def test_actual_frozen_evaluation_all_opponents(tmp_path):
    trainer = PPOTrainer(ppo_context(tmp_path))
    trainer.train(2)
    assert isinstance(trainer.agent_factory()(), PPOArgmaxAgent)       # main result (D-89)
    sampler = lambda: PPOAgent(trainer.model)
    metrics = evaluate(sampler, [RandomAgent, GreedyAgent, SmartAgent],
                       tmp_path / "eval", num_players=3, num_deals=1)
    assert {m.opponent for m in metrics} == {"Random", "Greedy", "Smart"}
    assert all(m.agent == "PPO" and m.rounds == 3 for m in metrics)
    again = evaluate(sampler, [SmartAgent], tmp_path / "eval2",
                     num_players=3, num_deals=1)
    assert again[0].mean_score == metrics[2].mean_score     # harness RNG makes sampling reproducible


def test_sample_evaluator_loads_the_ppo_final_checkpoint(tmp_path):
    trainer = PPOTrainer(ppo_context(tmp_path))
    trainer.train(2)
    trainer.save(tmp_path / "final")
    context = replace(ppo_context(tmp_path, total_rounds=0), options={},
                      dependency_checkpoints={"SMOKE-ppo-smoke-s0": tmp_path / "final"})
    evaluator = PPOSampleEvaluator(context)
    for name, tensor in trainer.model.state_dict().items():
        assert torch.equal(tensor, evaluator.model.state_dict()[name])
    assert isinstance(evaluator.agent_factory()(), PPOAgent)
    assert evaluator.train(0) == {}
    with pytest.raises(ValueError):
        evaluator.train(1)
    evaluator.save(tmp_path / "own")
    evaluator.load(tmp_path / "own")
    with pytest.raises(ValueError, match="trainer_options"):
        PPOSampleEvaluator(replace(context, options={"x": 1}))
    with pytest.raises(ValueError, match="depends_on"):
        PPOSampleEvaluator(replace(context, dependency_checkpoints={}))
    with pytest.raises(ValueError, match="players"):
        PPOSampleEvaluator(replace(context, num_players=4))


def test_real_spec3_quick_run_and_checkpoint(repo):
    import runpy

    root = Path(__file__).resolve().parents[1]
    config = (root / "configs/ppo-smoke.toml").read_text(encoding="utf-8")
    repo.write("configs/ppo-smoke.toml", config.replace("model_dim = 256", "model_dim = 32"))
    repo.write_runs([("SMOKE-ppo-smoke-s0", "SMOKE", "ppo-smoke", 0, "", "")])
    code, _, err = repo.cli("run", "SMOKE-ppo-smoke-s0", "--quick", "--fresh")
    assert code == 0, err
    quick = repo.root / "runs/quick"
    verify = runpy.run_path(str(root / "scripts/verify_ppo_smoke.py"))["verify"]
    verify(quick / "SMOKE-ppo-smoke-s0", quick / "checkpoints/SMOKE-ppo-smoke-s0/final")


def test_sample_run_row_evaluates_the_ppo_checkpoint_without_training(repo):
    """Secondary sampling result through the unchanged Spec 3 runner (D-85, D-89)."""
    import csv
    import json

    root = Path(__file__).resolve().parents[1]
    config = (root / "configs/ppo-smoke.toml").read_text(encoding="utf-8")
    repo.write("configs/ppo-smoke.toml", config.replace("model_dim = 256", "model_dim = 32"))
    repo.write("configs/ppo-sample-smoke.toml",
               (root / "configs/ppo-sample-smoke.toml").read_text(encoding="utf-8"))
    repo.write_runs([
        ("SMOKE-ppo-smoke-s0", "SMOKE", "ppo-smoke", 0, "", ""),
        ("SMOKE-ppo-sample-smoke-s0", "SMOKE", "ppo-sample-smoke", 0, "", "SMOKE-ppo-smoke-s0"),
    ])
    code, output, err = repo.cli("run", "SMOKE-ppo-sample-smoke-s0", "--quick", "--fresh")
    assert code != 0 and "SMOKE-ppo-smoke-s0" in output + err     # PPO run must finish first
    assert repo.cli("run", "SMOKE-ppo-smoke-s0", "--quick", "--fresh")[0] == 0
    code, _, err = repo.cli("run", "SMOKE-ppo-sample-smoke-s0", "--quick", "--fresh")
    assert code == 0, err

    quick = repo.root / "runs/quick"
    result = quick / "SMOKE-ppo-sample-smoke-s0"
    meta = json.loads((result / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "finished" and meta["rounds_done"] == 0
    assert meta["depends_on"] == ["SMOKE-ppo-smoke-s0"]
    with (result / "eval.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert {row["agent"] for row in rows} == {"PPO"} and len(rows) == 3
    assert not (result / "ppo_stats.csv").exists()

    # Same weights, sampling policy: identical to evaluating PPOAgent directly.
    trainer = PPOTrainer(TrainingContext(
        run_id="check", seed=0, num_players=3, device="cpu",
        options=meta_options(quick / "SMOKE-ppo-smoke-s0"), recorder=NullRecorder(),
        log_dir=repo.root / "unused", total_rounds=2,
    ))
    trainer.load(quick / "checkpoints/SMOKE-ppo-smoke-s0/final")
    direct = evaluate(lambda: PPOAgent(trainer.model), [RandomAgent, GreedyAgent, SmartAgent],
                      repo.root / "direct", num_players=3, num_deals=1)
    assert [float(row["mean_score"]) for row in rows] == [m.mean_score for m in direct]


def test_stored_old_log_probs_match_the_batched_theta_old(tmp_path):
    """Spec 04:101 storage format: log pi_old is recorded at sampling time."""
    from lexio_rl.training.ppo import legal_logits_and_values

    trainer = PPOTrainer(ppo_context(tmp_path))
    decisions = trainer._play_round()
    with torch.no_grad():
        logits, _, _ = legal_logits_and_values(
            trainer.model, [d.state for d in decisions], [d.legal for d in decisions])
        recomputed = torch.log_softmax(logits, -1).gather(
            1, torch.tensor([[d.chosen] for d in decisions])).squeeze(1)
    stored = torch.tensor([d.old_log_prob for d in decisions])
    assert torch.allclose(stored, recomputed, atol=1e-5)    # first-epoch ratios start at 1
    assert all(d.old_log_prob <= 0 for d in decisions)
    saved = decisions[0].to_saved()
    assert set(saved) == {"seat", "hand", "public", "legal", "chosen", "old_log_prob",
                          "reward", "last"}
    restored = type(decisions[0]).from_saved(saved)
    assert restored.chosen == decisions[0].chosen and restored.old_log_prob == decisions[0].old_log_prob


@pytest.mark.parametrize("beta", [0.0, 0.01, 0.05, 0.1, 0.2])   # D-21 tuning candidates
def test_every_entropy_coefficient_candidate_trains(tmp_path, beta):
    trainer = PPOTrainer(ppo_context(tmp_path, entropy_coef=beta, total_rounds=2))
    stats = trainer.train(2)
    assert trainer.entropy_coef == beta and trainer.updates_done == 1
    assert math.isfinite(stats["ppo_entropy"]) and stats["ppo_entropy"] >= 0


def test_results_folder_is_found_only_for_runner_log_dirs(tmp_path):
    """Guards the path coupling of ppo_stats.csv against changes in RepoPaths (D-85)."""
    from lexio_rl.experiments.paths import RepoPaths
    from lexio_rl.training.ppo import STATS_FILE

    paths = RepoPaths(tmp_path / "repo")
    for quick in (False, True):
        context = replace(ppo_context(tmp_path), run_id="SMOKE-ppo-smoke-s0",
                          log_dir=paths.log_dir("SMOKE-ppo-smoke-s0", quick=quick))
        assert PPOTrainer(context).stats_path == (
            paths.result_dir("SMOKE-ppo-smoke-s0", quick=quick) / STATS_FILE)
    assert PPOTrainer(ppo_context(tmp_path)).stats_path is None


def meta_options(result_dir: Path) -> dict:
    import json

    return json.loads((result_dir / "meta.json").read_text(encoding="utf-8"))["config"]["trainer_options"]


# Apple Silicon (MPS) has no float64: log-probabilities and sampling must widen on the CPU.

MPS_FLOAT64_ERROR = "Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64."


class MpsLikeScores(torch.Tensor):
    """Refuses float64 the way an MPS tensor does, until it is copied to the CPU."""

    def cpu(self, *args, **kwargs):
        return self.as_subclass(torch.Tensor).clone()

    def double(self, *args, **kwargs):
        raise TypeError(MPS_FLOAT64_ERROR)

    def to(self, *args, **kwargs):
        if torch.float64 in args or kwargs.get("dtype") is torch.float64:
            raise TypeError(MPS_FLOAT64_ERROR)
        return super().to(*args, **kwargs)


def test_log_prob_and_sampling_never_ask_the_device_for_float64():
    from lexio_rl.training.ppo import chosen_log_prob, sample_index

    plain = torch.tensor([0.3, -1.2, 2.0, 0.0])
    mps_like = plain.clone().as_subclass(MpsLikeScores)
    with pytest.raises(TypeError, match="float64"):
        mps_like.double()                      # the stand-in really refuses float64 on device
    assert chosen_log_prob(mps_like, 2) == float(torch.log_softmax(plain.double(), -1)[2])
    assert sample_index(mps_like, Random(5)) == sample_index(plain, Random(5))


def test_self_play_round_works_when_scores_cannot_be_float64_on_device(tmp_path, monkeypatch):
    trainer = PPOTrainer(ppo_context(tmp_path, total_rounds=1))
    score_actions = trainer.model.score_actions
    monkeypatch.setattr(trainer.model, "score_actions",
                        lambda *args, **kwargs: score_actions(*args, **kwargs).as_subclass(MpsLikeScores))
    decisions = trainer._play_round()
    assert decisions and all(math.isfinite(d.old_log_prob) and d.old_log_prob <= 0 for d in decisions)


# ppo_stats.csv is rewritten through a temporary file (resume must not lose kept rows).

def write_stats(path: Path, updates: int) -> str:
    from lexio_rl.training.ppo import STATS_COLUMNS

    lines = [",".join(STATS_COLUMNS)]
    lines += [f"{2 * u},{u},10,0.1,0.2,0.3,0.0,0.0,0.5" for u in range(1, updates + 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path.read_text(encoding="utf-8")


def test_stats_rewrite_failure_keeps_the_previous_file(tmp_path, monkeypatch):
    import csv

    trainer = PPOTrainer(ppo_context(tmp_path))
    trainer.stats_path = tmp_path / "ppo_stats.csv"
    before = write_stats(trainer.stats_path, updates=3)

    class CrashingWriter:
        def writerows(self, rows):
            raise OSError("disk full")

    monkeypatch.setattr(csv, "writer", lambda *args, **kwargs: CrashingWriter())
    with pytest.raises(OSError, match="disk full"):
        trainer._truncate_stats(keep_through=1)
    assert trainer.stats_path.read_text(encoding="utf-8") == before


def test_stats_rewrite_keeps_rows_through_the_resumed_update(tmp_path):
    trainer = PPOTrainer(ppo_context(tmp_path))
    trainer.stats_path = tmp_path / "ppo_stats.csv"
    before = write_stats(trainer.stats_path, updates=3)
    trainer._truncate_stats(keep_through=1)
    assert trainer.stats_path.read_text(encoding="utf-8").splitlines() == before.splitlines()[:2]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ppo_stats.csv"]


# A PPO [trainer_options] mistake is reported by list/status, before any run starts (D-75).

def ppo_config_text(options: dict) -> str:
    lines = ['extends = "tiny-base"', 'trainer = "ppo"', "[trainer_options]"]
    lines += [f"{key} = {value!r}" for key, value in options.items()]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "options,message",
    [
        ({**OPTIONS, "entropy_coeff": 0.01}, "entropy_coeff"),
        ({key: value for key, value in OPTIONS.items() if key != "gae_lambda"}, "gae_lambda"),
        ({**OPTIONS, "clip_epsilon": 1.5}, "Invalid PPO training options"),
    ],
)
def test_list_rejects_bad_ppo_options_before_running(repo, options, message):
    repo.write("configs/tiny.toml", ppo_config_text(options))
    for command in (["list"], ["status"]):
        code, _, err = repo.cli(*command)
        assert code == 2
        assert "configs/tiny.toml [trainer_options]" in err and message in err, err


def test_list_accepts_complete_ppo_options(repo):
    repo.write("configs/tiny.toml", ppo_config_text(OPTIONS))
    code, out, err = repo.cli("list")
    assert code == 0, err
