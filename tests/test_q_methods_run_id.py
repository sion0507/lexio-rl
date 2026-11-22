"""Spec 4-1/4-4: run-ID level interruption and exact resume for MC Q and Q-learning.

The trainer-only resume tests do not cover Spec 3's CheckpointStore, runner
metadata, retained learning curve or the real frozen Spec 2 harness. This file
drives the actual CLI with a run ID: an uninterrupted quick run is compared
with a run that is interrupted after the first latest checkpoint and resumed.
"""
import csv
import gzip
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from lexio_rl.experiments.registry import TRAINERS
from lexio_rl.training.mc_q import MonteCarloQTrainer
from lexio_rl.training.q_learning import QLearningTrainer
from test_sarsa import equal_nested

ROOT = Path(__file__).resolve().parents[1]

METHODS = [
    # trainer key, config name, checkpoint file, trainer class, evaluated agent name
    ("mc_q", "mc-q-smoke", "mc_q.pt", MonteCarloQTrainer, "MC Q"),
    ("q_learning", "q-learning-smoke", "q_learning.pt", QLearningTrainer, "Q-learning"),
]


def csv_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize(("key", "config_name", "checkpoint", "trainer_class", "agent"), METHODS)
def test_run_id_interruption_resumes_exactly(repo, monkeypatch, key, config_name, checkpoint,
                                             trainer_class, agent):
    config = (ROOT / "configs" / f"{config_name}.toml").read_text(encoding="utf-8")
    # Keep the production runner and real frozen Smart; shrink only model size and length.
    config = config.replace("model_dim = 256", "model_dim = 32")
    config = config.replace("[quick]\ntotal_rounds = 2\neval_interval = 1",
                            "[quick]\ntotal_rounds = 4\neval_interval = 2")
    assert "model_dim = 32" in config and "[quick]\ntotal_rounds = 4\neval_interval = 2" in config
    full_config, resume_config = f"{config_name}-continuous", f"{config_name}-resumed"
    for name in (full_config, resume_config):
        repo.write(f"configs/{name}.toml", config)
    full_id, resume_id = f"SMOKE-{full_config}-s17", f"SMOKE-{resume_config}-s17"
    repo.write_runs([
        (full_id, "SMOKE", full_config, 17, "", ""),
        (resume_id, "SMOKE", resume_config, 17, "", ""),
    ])

    code, _, err = repo.cli("run", full_id, "--quick", "--fresh")
    assert code == 0, err

    class InterruptAfterFirstCheckpoint(trainer_class):
        def train(self, num_rounds):
            if self.rounds_trained == 2:
                raise KeyboardInterrupt("Simulated termination after latest checkpoint")
            return super().train(num_rounds)

    monkeypatch.setitem(TRAINERS, key, InterruptAfterFirstCheckpoint)
    code, _, _ = repo.cli("run", resume_id, "--quick", "--fresh")
    assert code == 130
    quick = repo.root / "runs" / "quick"
    assert json.loads((quick / resume_id / "meta.json").read_text(encoding="utf-8"))[
        "status"] == "interrupted"
    latest = quick / "checkpoints" / resume_id / "latest"
    assert json.loads((latest / "progress.json").read_text(encoding="utf-8"))["rounds_done"] == 2
    assert (latest / checkpoint).is_file()
    assert not (quick / "checkpoints" / resume_id / "final").exists()

    monkeypatch.setitem(TRAINERS, key, trainer_class)
    code, output, err = repo.cli("run", resume_id, "--quick")
    assert code == 0, err
    assert "중간 체크포인트에서 이어서" in output
    meta = json.loads((quick / resume_id / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "finished" and meta["evaluator"] == "harness"
    assert meta["config"]["trainer"] == key and meta["rounds_done"] == 4
    assert any(entry["rounds"] == 2 for entry in meta["resumed"])

    # Weights, optimizer, FIFO replay, RNG and exploration progress all match bit for bit.
    snapshots = [
        torch.load(quick / "checkpoints" / run_id / "final" / checkpoint, weights_only=True)
        for run_id in (full_id, resume_id)
    ]
    equal_nested(*snapshots)
    assert snapshots[1]["rounds_trained"] == 4

    # Real harness outputs: curve at 0/2/4 rounds x 3 opponents, deal/seat rows per opponent.
    curve = csv_rows(quick / resume_id / "curve.csv")
    assert curve == csv_rows(quick / full_id / "curve.csv")
    assert {int(row["rounds"]) for row in curve} == {0, 2, 4} and len(curve) == 9
    summaries = csv_rows(quick / resume_id / "eval.csv")
    assert {row["opponent"] for row in summaries} == {"Random", "Greedy", "Smart"}
    assert all(row["agent"] == agent and int(row["rounds"]) == 3 for row in summaries)
    for left, right in zip(csv_rows(quick / full_id / "eval.csv"), summaries, strict=True):
        assert {k: v for k, v in left.items() if "time" not in k} == {
            k: v for k, v in right.items() if "time" not in k
        }
    with gzip.open(quick / resume_id / "eval_deals.csv.gz", "rt", encoding="utf-8",
                   newline="") as file:
        deals = list(csv.DictReader(file))
    assert len(deals) == 9
    assert {(row["opponent"], int(row["seat"])) for row in deals} == {
        (opponent, seat) for opponent in ("Random", "Greedy", "Smart") for seat in range(3)
    }
