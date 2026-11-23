"""Validate real quick artifacts and safely load the final Q-learning checkpoint."""
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, pstdev

import torch

from lexio_rl.experiments.interfaces import TrainingContext
from lexio_rl.experiments.recorder import NullRecorder
from lexio_rl.training.q_learning import QLearningTrainer

RUN_ID = "SMOKE-q-learning-smoke-s0"


def verify(result_dir: Path, checkpoint_dir: Path) -> dict:
    meta = json.loads((result_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "finished" and meta["evaluator"] == "harness", meta
    assert meta["config"]["trainer"] == "q_learning" and meta["config"]["quick"]
    assert meta["rounds_done"] == 2
    with (result_dir / "curve.csv").open(encoding="utf-8", newline="") as f:
        curve = list(csv.DictReader(f))
    assert len(curve) == 9 and {int(r["rounds"]) for r in curve} == {0, 1, 2}
    with (result_dir / "eval.csv").open(encoding="utf-8", newline="") as f:
        summaries = list(csv.DictReader(f))
    with gzip.open(result_dir / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as f:
        deals = list(csv.DictReader(f))
    assert len(summaries) == 3 and len(deals) == 9
    assert {r["opponent"] for r in summaries} == {"Random", "Greedy", "Smart"}
    for row in summaries:
        detail = [r for r in deals if r["opponent"] == row["opponent"]]
        assert row["agent"] == "Q-learning" and int(row["rounds"]) == 3
        assert {int(r["seat"]) for r in detail} == {0, 1, 2}
        assert all(int(r["deal_id"]) == 0 and r["agent"] == "Q-learning" for r in detail)
        scores = [float(r["score"]) for r in detail]
        assert abs(float(row["mean_score"]) - mean(scores)) < 1e-12
        assert abs(float(row["score_std"]) - pstdev(scores)) < 1e-12
        assert abs(float(row["win_rate"]) - mean(int(r["rank"]) == 1 for r in detail)) < 1e-12
    progress = json.loads((checkpoint_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["rounds_done"] == 2
    context = TrainingContext(
        run_id=meta["run_id"], seed=meta["seed"], num_players=meta["config"]["num_players"],
        device="cpu", options=meta["config"]["trainer_options"], recorder=NullRecorder(),
        log_dir=result_dir, total_rounds=meta["config"]["total_rounds"],
    )
    trainer = QLearningTrainer(context)
    trainer.load(checkpoint_dir)
    assert trainer.rounds_trained == 2
    assert trainer.total_rounds == meta["config"]["total_rounds"] == 2
    assert "planned_rounds" not in trainer.context.options
    assert abs(trainer.epsilon - trainer.epsilon_end) < 1e-12
    with (result_dir / "logs/train_log.csv").open(encoding="utf-8", newline="") as f:
        epsilon_rows = [r for r in csv.DictReader(f) if r["key"] == "td_epsilon"]
    assert {int(r["rounds"]) for r in epsilon_rows} == {1, 2}
    for row in epsilon_rows:
        fraction = min(1.0, int(row["rounds"]) / (trainer.total_rounds * trainer.decay_fraction))
        expected = trainer.epsilon_start + fraction * (trainer.epsilon_end - trainer.epsilon_start)
        assert abs(float(row["value"]) - expected) < 1e-12
    assert trainer.updates_done == 2 * trainer.updates_per_round
    assert trainer.target_syncs == trainer.updates_done // trainer.target_update_interval
    assert 0 < len(trainer.buffer) <= trainer.capacity
    assert all(torch.isfinite(t).all() for t in trainer.model.state_dict().values())
    assert all(torch.isfinite(t).all() for t in trainer.target_model.state_dict().values())
    assert any(not x.done and x.next_legal_actions for x in trainer.buffer)
    evidence = {"rounds": trainer.rounds_trained, "optimizer_steps": trainer.updates_done,
                "total_rounds": trainer.total_rounds, "epsilon": trainer.epsilon,
                "target_syncs": trainer.target_syncs, "replay_size": len(trainer.buffer),
                "curve_rows": len(curve), "eval_rows": len(summaries), "deal_rows": len(deals),
                "evaluation": summaries}
    print(json.dumps(evidence, indent=2))
    return evidence


if __name__ == "__main__":
    root = Path("runs/quick")
    verify(root / RUN_ID, root / "checkpoints" / RUN_ID / "final")
