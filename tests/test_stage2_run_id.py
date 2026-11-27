"""Spec 5 (#42~#44): stage-2 quick runs through the real Spec 3 runner and Spec 2 harness."""
import csv
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from lexio_rl.experiments.registry import TRAINERS
from lexio_rl.training.mc_q import MonteCarloQTrainer
from test_mc_q_run_id import equal_nested

ROOT = Path(__file__).resolve().parents[1]


def csv_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def small_base() -> str:
    config = (ROOT / "configs/mc-q-smoke.toml").read_text(encoding="utf-8")
    config = config.replace("model_dim = 256", "model_dim = 32")
    config = config.replace("[quick]\ntotal_rounds = 2\neval_interval = 1",
                            "[quick]\ntotal_rounds = 4\neval_interval = 2")
    assert "model_dim = 32" in config and "total_rounds = 4" in config
    return config


def stage2_config(name: str) -> str:
    return (ROOT / f"configs/{name}.toml").read_text(encoding="utf-8")


def interrupted_then_resumed(repo, monkeypatch, full_id, resume_id, trainer_name="mc_q",
                             trainer_cls=MonteCarloQTrainer):
    code, _, err = repo.cli("run", full_id, "--quick", "--fresh")
    assert code == 0, err

    class InterruptAfterFirstCheckpoint(trainer_cls):
        def train(self, num_rounds):
            if self.rounds_trained == 2:
                raise KeyboardInterrupt("Simulated termination after latest checkpoint")
            return super().train(num_rounds)

    monkeypatch.setitem(TRAINERS, trainer_name, InterruptAfterFirstCheckpoint)
    code, _, _ = repo.cli("run", resume_id, "--quick", "--fresh")
    assert code == 130
    monkeypatch.setitem(TRAINERS, trainer_name, trainer_cls)
    code, output, err = repo.cli("run", resume_id, "--quick")
    assert code == 0, err
    assert "중간 체크포인트에서 이어서" in output
    return repo.root / "runs" / "quick"


def test_s2_b1_quick_run_resumes_exactly(repo, monkeypatch):
    repo.write("configs/mc-q-smoke.toml", small_base())
    for name in ("s2-b1-continuous", "s2-b1-resumed"):
        repo.write(f"configs/{name}.toml", stage2_config("s2-b1-smoke"))
    full_id, resume_id = "SMOKE-s2-b1-continuous-s3", "SMOKE-s2-b1-resumed-s3"
    repo.write_runs([
        (full_id, "SMOKE", "s2-b1-continuous", 3, "", ""),
        (resume_id, "SMOKE", "s2-b1-resumed", 3, "", ""),
    ])
    quick = interrupted_then_resumed(repo, monkeypatch, full_id, resume_id)

    for run_id in (full_id, resume_id):
        folder = quick / run_id
        assert {"meta.json", "curve.csv", "eval.csv", "eval_deals.csv.gz"} <= {p.name for p in folder.iterdir()}
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        assert meta["status"] == "finished" and meta["config"]["trainer_options"]["belief_level"] == "b1"
    assert not (repo.root / "results").exists()      # quick results never enter results/ (D-65)

    snapshots = [torch.load(quick / "checkpoints" / run_id / "final" / "mc_q.pt", weights_only=True)
                 for run_id in (full_id, resume_id)]
    equal_nested(*snapshots)
    assert csv_rows(quick / resume_id / "curve.csv") == csv_rows(quick / full_id / "curve.csv")
    summaries = csv_rows(quick / resume_id / "eval.csv")
    assert {row["opponent"] for row in summaries} == {"Random", "Greedy", "Smart"}
    assert all(row["agent"] == "MC Q-B1" for row in summaries)
