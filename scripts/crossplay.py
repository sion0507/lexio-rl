"""1단계 교차 대전 (D-19·D-51·D-104, #32).

본 실험(시드 200~204)의 최종 체크포인트끼리 한 테이블에 앉혀 공식 평가 분배 3,334개 × 좌석 회전 3으로
평가한다. 방법 쌍마다 좌석 구성 두 개(A 1석 + B 2석, B 1석 + A 2석)를 따로 기록하고(D-51), 같은
시드끼리 맞붙인다. 평가 에이전트는 각 학습기의 주 평가 에이전트(PPO-argmax, Q 계열 greedy, D-89).

    uv run --locked python scripts/crossplay.py [--jobs 4]

결과: results/crossplay-s1/<A>-1_<B>-2/s<시드>/(eval.csv, eval_deals.csv.gz, meta.json),
results/crossplay-s1/crossplay_runs.csv(시드별), crossplay_summary.csv(시드 평균과 95% 신뢰구간).
이미 eval.csv가 있는 조합은 건너뛰므로 중단되면 같은 명령으로 이어서 돈다.
"""

import argparse
import csv
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "crossplay-s1"
RUNS = {
    "PPO": "S1-PPO-ppo-ent005-main-s{}",
    "MC": "S1-MC-mcq-v4-main-s{}",
    "SARSA": "S1-SARSA-sarsa-v3-main-s{}",
    "QL": "S1-QL-ql-v1-main-s{}",
}
SEEDS = (200, 201, 202, 203, 204)
NUM_DEALS = 3334


def load_agent_factory(run_id, device, scratch):
    from lexio_rl.experiments.checkpoints import CheckpointStore
    from lexio_rl.experiments.interfaces import TrainingContext
    from lexio_rl.experiments.paths import RepoPaths
    from lexio_rl.experiments.recorder import NullRecorder
    from lexio_rl.experiments.registry import get_trainer_factory

    meta = json.loads((ROOT / "results" / run_id / "meta.json").read_text(encoding="utf-8"))
    if meta["status"] != "finished" or meta["rounds_done"] != meta["config"]["total_rounds"]:
        raise ValueError(f"{run_id}: 끝나지 않은 실행")
    config = meta["config"]
    context = TrainingContext(
        run_id=run_id, seed=meta["seed"], num_players=config["num_players"], device=device,
        options=config["trainer_options"], recorder=NullRecorder(), log_dir=Path(scratch),
        total_rounds=config["total_rounds"],
    )
    trainer = get_trainer_factory(config["trainer"])(context)
    final = CheckpointStore(RepoPaths.discover().checkpoint_root()).final_dir(run_id)
    if not final.is_dir():
        raise FileNotFoundError(f"{run_id}: 최종 체크포인트 없음 ({final})")
    trainer.load(final)
    return trainer.agent_factory(), meta["git"]["commit"]


def job(args):
    focal, opponent, seed, threads = args
    import torch

    from lexio_rl.evaluation import evaluate
    from lexio_rl.experiments.environment_info import git_state, select_device

    torch.set_num_threads(threads)
    out = OUT / f"{focal}-1_{opponent}-2" / f"s{seed}"
    if (out / "eval.csv").exists():
        return out
    device = select_device()
    with tempfile.TemporaryDirectory() as scratch:
        focal_factory, focal_commit = load_agent_factory(RUNS[focal].format(seed), device, scratch)
        opponent_factory, opponent_commit = load_agent_factory(RUNS[opponent].format(seed), device, scratch)
        tmp = out.with_name(out.name + ".partial")
        (metrics,) = evaluate(focal_factory, [opponent_factory], tmp, num_players=3, num_deals=NUM_DEALS)
    meta = {
        "focal_run": RUNS[focal].format(seed), "opponent_run": RUNS[opponent].format(seed),
        "focal_run_commit": focal_commit, "opponent_run_commit": opponent_commit,
        "seats": {"focal": 1, "opponent": 2}, "num_deals": NUM_DEALS, "device": device,
        "script_git": git_state(ROOT),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.rename(out)
    print(f"{focal} 1석 + {opponent} 2석 s{seed}: {metrics.mean_score:.3f}", flush=True)
    return out


def summarize():
    from lexio_rl.experiments.aggregate import confidence_interval

    rows = []
    for focal, opponent in permutations(RUNS, 2):
        for seed in SEEDS:
            path = OUT / f"{focal}-1_{opponent}-2" / f"s{seed}" / "eval.csv"
            (r,) = csv.DictReader(path.open(encoding="utf-8"))
            rows.append({"focal": focal, "opponent": opponent, "seed": seed, "focal_agent": r["agent"],
                         "opponent_agent": r["opponent"], "rounds": r["rounds"], "mean_score": r["mean_score"],
                         "score_std": r["score_std"], "win_rate": r["win_rate"]})
    with (OUT / "crossplay_runs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for focal, opponent in permutations(RUNS, 2):
        sel = [r for r in rows if r["focal"] == focal and r["opponent"] == opponent]
        score = confidence_interval([float(r["mean_score"]) for r in sel])
        win = confidence_interval([float(r["win_rate"]) for r in sel])
        summary.append({"focal": focal, "opponent": opponent, "seats": "focal 1 + opponent 2",
                        "n_seeds": score.n, "mean_score": f"{score.mean:.4f}",
                        "ci95_low": f"{score.low:.4f}", "ci95_high": f"{score.high:.4f}",
                        "win_rate": f"{win.mean:.4f}"})
    with (OUT / "crossplay_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(f"{s['focal']:6}1석 + {s['opponent']:6}2석  {s['mean_score']:>8} [{s['ci95_low']}, {s['ci95_high']}]  승률 {s['win_rate']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(a, b, s, args.threads) for a, b in permutations(RUNS, 2) for s in SEEDS]
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        list(pool.map(job, jobs))  # 하나라도 실패하면 여기서 예외로 멈춤
    summarize()


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
