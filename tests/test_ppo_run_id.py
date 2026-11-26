"""Spec 4-2: run-ID level interruption and exact resume for PPO through the real Spec 3 CLI.

The rollout size (3 rounds) does not divide the curve interval (2 rounds), so the
latest checkpoint holds a half-full rollout. The run is killed after an update has
already written its results-folder statistics but before the next checkpoint, and
the resumed run must match an uninterrupted one bit for bit.
"""
import csv
import gzip
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from lexio_rl.experiments.registry import TRAINERS
from lexio_rl.training.ppo import CHECKPOINT_FILE, STATS_COLUMNS, STATS_FILE, PPOTrainer
from test_sarsa import equal_nested

ROOT = Path(__file__).resolve().parents[1]


def csv_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_run_id_interruption_resumes_exactly(repo, monkeypatch):
    config = (ROOT / "configs" / "ppo-smoke.toml").read_text(encoding="utf-8")
    replacements = {
        "model_dim = 256": "model_dim = 32",
        "rounds_per_update = 2": "rounds_per_update = 3",
        "[quick]\ntotal_rounds = 2\neval_interval = 1": "[quick]\ntotal_rounds = 4\neval_interval = 2",
    }
    for old, new in replacements.items():
        assert old in config
        config = config.replace(old, new)
    full_config, resume_config = "ppo-smoke-continuous", "ppo-smoke-resumed"
    for name in (full_config, resume_config):
        repo.write(f"configs/{name}.toml", config)
    full_id, resume_id = f"SMOKE-{full_config}-s17", f"SMOKE-{resume_config}-s17"
    repo.write_runs([
        (full_id, "SMOKE", full_config, 17, "", ""),
        (resume_id, "SMOKE", resume_config, 17, "", ""),
    ])

    code, _, err = repo.cli("run", full_id, "--quick", "--fresh")
    assert code == 0, err

    class KilledDuringSecondChunk(PPOTrainer):
        def _play_round(self):
            if self.rounds_trained == 3:     # after the round-3 update, before the round-4 checkpoint
                raise KeyboardInterrupt("Simulated termination")
            return super()._play_round()

    monkeypatch.setitem(TRAINERS, "ppo", KilledDuringSecondChunk)
    code, _, _ = repo.cli("run", resume_id, "--quick", "--fresh")
    assert code == 130
    quick = repo.root / "runs" / "quick"
    latest = quick / "checkpoints" / resume_id / "latest"
    assert json.loads((latest / "progress.json").read_text(encoding="utf-8"))["rounds_done"] == 2
    partial = torch.load(latest / CHECKPOINT_FILE, weights_only=True)
    assert partial["pending_rounds"] == 2 and partial["updates_done"] == 0
    # The interrupted attempt already wrote update 1, which the resume must recompute.
    assert len(csv_rows(quick / resume_id / STATS_FILE)) == 1

    monkeypatch.setitem(TRAINERS, "ppo", PPOTrainer)
    code, output, err = repo.cli("run", resume_id, "--quick")
    assert code == 0, err
    assert "중간 체크포인트에서 이어서" in output
    meta = json.loads((quick / resume_id / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "finished" and meta["evaluator"] == "harness"
    assert meta["config"]["trainer"] == "ppo" and meta["rounds_done"] == 4

    snapshots = [torch.load(quick / "checkpoints" / run_id / "final" / CHECKPOINT_FILE,
                            weights_only=True) for run_id in (full_id, resume_id)]
    equal_nested(*snapshots)
    assert snapshots[1]["rounds_trained"] == 4 and snapshots[1]["updates_done"] == 2
    assert snapshots[1]["pending"] == []

    stats = csv_rows(quick / resume_id / STATS_FILE)
    assert stats == csv_rows(quick / full_id / STATS_FILE)
    assert [int(row["update"]) for row in stats] == [1, 2]
    assert [int(row["rounds"]) for row in stats] == [3, 4]
    assert list(stats[0]) == list(STATS_COLUMNS)

    curve = csv_rows(quick / resume_id / "curve.csv")
    assert curve == csv_rows(quick / full_id / "curve.csv")
    assert {int(row["rounds"]) for row in curve} == {0, 2, 4} and len(curve) == 9
    summaries = csv_rows(quick / resume_id / "eval.csv")
    assert all(row["agent"] == "PPO-argmax" and int(row["rounds"]) == 3 for row in summaries)
    for left, right in zip(csv_rows(quick / full_id / "eval.csv"), summaries, strict=True):
        assert {k: v for k, v in left.items() if "time" not in k} == {
            k: v for k, v in right.items() if "time" not in k}
    with gzip.open(quick / resume_id / "eval_deals.csv.gz", "rt", encoding="utf-8",
                   newline="") as file:
        assert len(list(csv.DictReader(file))) == 9
