"""Validate real PPO quick-run artifacts and safely load the final PPO checkpoint (#28)."""
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, pstdev

import torch

from lexio_rl.experiments.interfaces import TrainingContext
from lexio_rl.experiments.recorder import NullRecorder
from lexio_rl.training.ppo import STATS_COLUMNS, STATS_FILE, STATS_METRICS, PPOTrainer

RUN_ID = "SMOKE-ppo-smoke-s0"


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def verify(result_dir: Path, checkpoint_dir: Path) -> dict:
    meta = json.loads((result_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "finished" and meta["evaluator"] == "harness", meta
    assert meta["config"]["trainer"] == "ppo" and meta["config"]["quick"]
    assert meta["rounds_done"] == meta["config"]["total_rounds"] == 2
    curve = _rows(result_dir / "curve.csv")
    assert len(curve) == 9 and {int(r["rounds"]) for r in curve} == {0, 1, 2}
    summaries = _rows(result_dir / "eval.csv")
    with gzip.open(result_dir / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as f:
        deals = list(csv.DictReader(f))
    assert len(summaries) == 3 and len(deals) == 9
    assert {r["opponent"] for r in summaries} == {"Random", "Greedy", "Smart"}
    for row in summaries:
        detail = [r for r in deals if r["opponent"] == row["opponent"]]
        assert row["agent"] == "PPO-argmax" and int(row["rounds"]) == 3   # main result (D-89)
        assert {int(r["seat"]) for r in detail} == {0, 1, 2}
        scores = [float(r["score"]) for r in detail]
        assert abs(float(row["mean_score"]) - mean(scores)) < 1e-12
        assert abs(float(row["score_std"]) - pstdev(scores)) < 1e-12
        assert abs(float(row["win_rate"]) - mean(int(r["rank"]) == 1 for r in detail)) < 1e-12

    # D-85: per-update PPO statistics are kept next to the committed results.
    stats = _rows(result_dir / STATS_FILE)
    assert stats and list(stats[0]) == list(STATS_COLUMNS)
    assert [int(r["update"]) for r in stats] == list(range(1, len(stats) + 1))
    assert int(stats[-1]["rounds"]) == meta["rounds_done"]
    assert all(math.isfinite(float(r[k])) for r in stats for k in STATS_METRICS)
    entropies = [float(r["entropy"]) for r in stats]
    assert all(e >= 0 for e in entropies)

    progress = json.loads((checkpoint_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["rounds_done"] == 2
    options = meta["config"]["trainer_options"]
    context = TrainingContext(
        run_id=meta["run_id"], seed=meta["seed"], num_players=meta["config"]["num_players"],
        device="cpu", options=options, recorder=NullRecorder(),
        log_dir=result_dir, total_rounds=meta["config"]["total_rounds"],
    )
    trainer = PPOTrainer(context)
    trainer.load(checkpoint_dir)
    assert trainer.rounds_trained == 2 and trainer.pending == [] and trainer.pending_rounds == 0
    assert trainer.updates_done == len(stats) == math.ceil(2 / options["rounds_per_update"])
    assert all(torch.isfinite(t).all() for t in trainer.model.state_dict().values())
    with (result_dir / "logs/train_log.csv").open(encoding="utf-8", newline="") as f:
        logged = [r for r in csv.DictReader(f) if r["key"] == "ppo_entropy"]
    assert logged and abs(float(logged[-1]["value"]) - entropies[-1]) < 1e-12
    evidence = {"rounds": trainer.rounds_trained, "updates": trainer.updates_done,
                "optimizer_steps": trainer.optimizer_steps, "entropy": entropies,
                "curve_rows": len(curve), "eval_rows": len(summaries), "deal_rows": len(deals),
                "evaluation": summaries}
    print(json.dumps(evidence, indent=2))
    return evidence


if __name__ == "__main__":
    root = Path("runs/quick")
    verify(root / RUN_ID, root / "checkpoints" / RUN_ID / "final")
