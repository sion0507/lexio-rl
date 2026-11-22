"""Reproducible, non-tuning MC Q pilot benchmark.

This is NOT the pre-registered 3,334-deal final research experiment. Fixed
evaluation deals are used at all checkpoints; seeds are independent runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from lexio_rl.agents import GreedyAgent, RandomAgent, SmartAgent
from lexio_rl.evaluation import evaluate
from lexio_rl.experiments.interfaces import TrainingContext
from lexio_rl.experiments.recorder import NullRecorder
from lexio_rl.training.mc_q import MonteCarloQTrainer


def run(seeds: list[int], checkpoints: list[int], num_deals: int, out: Path) -> list[dict]:
    if not checkpoints or checkpoints[0] != 0 or checkpoints != sorted(set(checkpoints)):
        raise ValueError("Checkpoints must be sorted, distinct, and start at zero")
    if num_deals <= 0:
        raise ValueError("Must evaluate at least one deal")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    factories = [RandomAgent, GreedyAgent, SmartAgent]
    for seed in seeds:
        cfg = {
            "model_dim": 256, "attention_heads": 4,
            "learning_rate": 1e-4,
            "buffer_capacity": 2048,
            "batch_size": 32,
            "updates_per_round": 1,
            "planned_rounds": checkpoints[-1],
            "epsilon_start": 1.0,
            "epsilon_end": 0.05,
            "decay_fraction": 0.30,
        }
        context = TrainingContext(
            run_id=f"MCQ-pilot-s{seed}", seed=seed, num_players=3, device="cpu",
            options=cfg, recorder=NullRecorder(),
            log_dir=out / f"seed-{seed}",
        )
        trainer = MonteCarloQTrainer(context)
        completed = 0
        train_total_seconds = 0.0
        for target in checkpoints:
            stats = {}
            if target > completed:
                start = time.perf_counter()
                stats = dict(trainer.train(target - completed))
                train_total_seconds += time.perf_counter() - start
            completed = target
            t_eval = time.perf_counter()
            evaluation = evaluate(
                trainer.agent_factory(), factories,
                out / f"seed-{seed}" / f"rounds-{target}",
                num_players=3, num_deals=num_deals,
            )
            eval_time = time.perf_counter() - t_eval
            for m in evaluation:
                row = {
                    "seed": seed,
                    "trained_rounds": target,
                    "opponent": m.opponent,
                    "evaluation_deals": num_deals,
                    "evaluation_games": m.rounds,
                    "mean_raw_score": m.mean_score,
                    "score_std": m.score_std,
                    "win_rate": m.win_rate,
                    "decision_seconds": m.decision_time_seconds,
                    "epsilon": trainer.epsilon,
                    "buffer_size": len(trainer.buffer),
                    "mc_q_loss": stats.get("mc_q_loss"),
                    "training_seconds_total": round(train_total_seconds, 3),
                    "evaluation_seconds": round(eval_time, 3),
                }
                rows.append(row)
                print("BENCHMARK " + json.dumps(row, ensure_ascii=False), flush=True)
            fieldnames = list(rows[0])
            with (out / "benchmark.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
    (out / "settings.json").write_text(
        json.dumps(
            {"seeds": seeds, "checkpoints": checkpoints, "num_deals": num_deals,
             "agent": "MC Q", "evaluation_opponents": ["Random", "Greedy", "Smart"],
             "note": "Exploratory pilot only, not final result"},
            indent=2,
        ),
        encoding="utf-8",
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 23])
    p.add_argument("--checkpoints", nargs="+", type=int, default=[0, 200, 1000, 2500])
    p.add_argument("--deals", type=int, default=40)
    p.add_argument("--out", type=Path, default=Path("runs/quick/mcq-benchmark"))
    args = p.parse_args()
    run(args.seeds, args.checkpoints, args.deals, args.out)
