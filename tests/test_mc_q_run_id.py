"""Spec 4-1: MC Q through the actual Spec 3 runner, real frozen Spec 2 harness and run IDs.

Issue #24: "실행 ID로 빠른 학습을 재현하고, 저장·로드한 가중치·옵티마이저·버퍼·난수·탐색 진행
상태를 사용해 같은 조건의 연속 실행과 대조합니다" and "실제 스펙 2 하네스로 탐색 없는 greedy
정책을 평가해 곡선과 분배·좌석별 결과를 생성합니다". The trainer-only tests in test_mc_q.py do
not cover the CheckpointStore, runner metadata, curve continuation or runner-built evaluation.
"""
import csv
import gzip
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from lexio_rl.experiments.registry import TRAINERS
from lexio_rl.training.mc_q import MonteCarloQTrainer

ROOT = Path(__file__).resolve().parents[1]


def equal_nested(left, right):
    """Bitwise equality of nested checkpoint snapshots (tensors, containers, scalars)."""
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal_nested(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal_nested(a, b)
    else:
        assert left == right


def csv_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_run_id_interruption_resumes_exactly_with_real_harness(repo, monkeypatch):
    config = (ROOT / "configs/mc-q-smoke.toml").read_text(encoding="utf-8")
    # Keep the production runner and real frozen Smart; shrink only model size and length.
    config = config.replace("model_dim = 256", "model_dim = 32")
    config = config.replace("[quick]\ntotal_rounds = 2\neval_interval = 1",
                            "[quick]\ntotal_rounds = 4\neval_interval = 2")
    assert "model_dim = 32" in config and "[quick]\ntotal_rounds = 4\neval_interval = 2" in config
    for name in ("mc-q-continuous", "mc-q-resumed"):
        repo.write(f"configs/{name}.toml", config)
    full_id, resume_id = "SMOKE-mc-q-continuous-s17", "SMOKE-mc-q-resumed-s17"
    repo.write_runs([
        (full_id, "SMOKE", "mc-q-continuous", 17, "", ""),
        (resume_id, "SMOKE", "mc-q-resumed", 17, "", ""),
    ])

    code, _, err = repo.cli("run", full_id, "--quick", "--fresh")
    assert code == 0, err

    class InterruptAfterFirstCheckpoint(MonteCarloQTrainer):
        def train(self, num_rounds):
            if self.rounds_trained == 2:
                raise KeyboardInterrupt("Simulated termination after latest checkpoint")
            return super().train(num_rounds)

    monkeypatch.setitem(TRAINERS, "mc_q", InterruptAfterFirstCheckpoint)
    code, _, _ = repo.cli("run", resume_id, "--quick", "--fresh")
    assert code == 130
    quick = repo.root / "runs" / "quick"
    assert json.loads((quick / resume_id / "meta.json").read_text(encoding="utf-8"))[
        "status"] == "interrupted"
    latest = quick / "checkpoints" / resume_id / "latest"
    assert json.loads((latest / "progress.json").read_text(encoding="utf-8"))["rounds_done"] == 2
    assert (latest / "mc_q.pt").is_file()
    assert not (quick / "checkpoints" / resume_id / "final").exists()

    monkeypatch.setitem(TRAINERS, "mc_q", MonteCarloQTrainer)
    code, output, err = repo.cli("run", resume_id, "--quick")
    assert code == 0, err
    assert "중간 체크포인트에서 이어서" in output
    meta = json.loads((quick / resume_id / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "finished" and meta["evaluator"] == "harness"
    assert meta["config"]["trainer"] == "mc_q" and meta["rounds_done"] == 4
    assert any(entry["rounds"] == 2 for entry in meta["resumed"])

    # Weights, optimizer, FIFO replay, RNG and exploration progress all match bit for bit.
    snapshots = [
        torch.load(quick / "checkpoints" / run_id / "final" / "mc_q.pt", weights_only=True)
        for run_id in (full_id, resume_id)
    ]
    equal_nested(*snapshots)
    assert snapshots[1]["rounds_trained"] == 4

    # The runner hands the quick run's own length to the epsilon schedule (D-79):
    # 30% of 4 rounds has elapsed by round 2, so exploration is already at epsilon_end.
    log = csv_rows(quick / resume_id / "logs" / "train_log.csv")
    epsilons = {int(row["rounds"]): float(row["value"]) for row in log
                if row["key"] == "mc_q_epsilon"}
    assert epsilons == pytest.approx({2: 0.05, 4: 0.05})

    # Real harness outputs: curve at 0/2/4 rounds x 3 opponents, deal/seat rows per opponent.
    curve = csv_rows(quick / resume_id / "curve.csv")
    assert curve == csv_rows(quick / full_id / "curve.csv")
    assert {int(row["rounds"]) for row in curve} == {0, 2, 4} and len(curve) == 9
    summaries = csv_rows(quick / resume_id / "eval.csv")
    assert {row["opponent"] for row in summaries} == {"Random", "Greedy", "Smart"}
    assert all(row["agent"] == "MC Q" and int(row["rounds"]) == 3 for row in summaries)
    for left, right in zip(csv_rows(quick / full_id / "eval.csv"), summaries, strict=True):
        assert {k: v for k, v in left.items() if "time" not in k} == {
            k: v for k, v in right.items() if "time" not in k
        }
    with gzip.open(quick / resume_id / "eval_deals.csv.gz", "rt", encoding="utf-8",
                   newline="") as file:
        deals = list(csv.DictReader(file))
    assert {(row["opponent"], int(row["seat"])) for row in deals} == {
        (opponent, seat) for opponent in ("Random", "Greedy", "Smart") for seat in range(3)
    }
    for row in summaries:
        scores = [float(d["score"]) for d in deals if d["opponent"] == row["opponent"]]
        assert float(row["mean_score"]) == pytest.approx(sum(scores) / len(scores), abs=1e-12)
