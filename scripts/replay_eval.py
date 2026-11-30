"""제공 가중치로 공식 최종 평가의 앞쪽 분배를 다시 돌려, 기록된 eval_deals.csv.gz와 판 단위로 비교한다 (재현 확인용).

학습하지 않고 checkpoints/<실행 ID>/final/(GitHub Release의 <실행 ID>.zip)만 쓴다. meta.json의 depends_on에 적힌
선행 실행(예: Oracle 일치율 기준 S2-Oracle-s2-oracle-s200, B4의 B3·B0·가치망)의 최종 체크포인트도 있어야 한다.
학습이 없는 평가 전용 실행(B4, PPO 샘플링: total_rounds = 0)은 선행 체크포인트만 있으면 된다.
평가 분배와 좌석별 난수는 분배 수와 무관하므로 앞쪽 N개 분배의 점수는 공식 평가의 같은 판과 같아야 한다.

    uv run --locked python scripts/replay_eval.py S2-B2-s2-b2-s200 [--deals 100] [--opponent Smart] [--device cpu]

결과는 runs/replay/<실행 ID>/(git 제외)에 쓴다. 다른 판이 하나라도 있으면 종료 코드 1.
"""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def scores(path, opponent, deals):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        return {(int(r["deal_id"]), int(r["seat"])): int(r["score"])
                for r in csv.DictReader(file) if r["opponent"] == opponent and int(r["deal_id"]) < deals}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--deals", type=int, default=100)
    parser.add_argument("--opponent", default="Smart")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from lexio_rl.evaluation import evaluate
    from lexio_rl.experiments.checkpoints import CheckpointStore
    from lexio_rl.experiments.environment_info import select_device
    from lexio_rl.experiments.interfaces import TrainingContext
    from lexio_rl.experiments.paths import RepoPaths
    from lexio_rl.experiments.recorder import NullRecorder
    from lexio_rl.experiments.registry import get_trainer_factory, resolve_opponent

    meta = json.loads((ROOT / "results" / args.run_id / "meta.json").read_text(encoding="utf-8"))
    config = meta["config"]
    store = CheckpointStore(RepoPaths.discover().checkpoint_root())
    trained = config["total_rounds"] > 0          # 평가 전용 실행의 final/에는 학습된 값이 없음
    needed = {run: store.final_dir(run) for run in ((args.run_id,) if trained else ()) + tuple(meta["depends_on"])}
    missing = [run for run, directory in needed.items() if not directory.is_dir()]
    if missing:
        sys.exit(f"최종 체크포인트 없음: {', '.join(missing)} (Release에서 <실행 ID>.zip을 받아 checkpoints/<실행 ID>/final/에 풂)")

    out = ROOT / "runs" / "replay" / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    context = TrainingContext(
        run_id=args.run_id, seed=meta["seed"], num_players=config["num_players"], device=device,
        options=config["trainer_options"], recorder=NullRecorder(), log_dir=out,
        dependency_checkpoints={run: needed[run] for run in meta["depends_on"]}, total_rounds=config["total_rounds"],
    )
    trainer = get_trainer_factory(config["trainer"])(context)
    if trained:
        trainer.load(needed[args.run_id])
    evaluate(trainer.agent_factory(), [resolve_opponent(args.opponent)], out,
             num_players=config["num_players"], num_deals=args.deals)

    old = scores(ROOT / "results" / args.run_id / "eval_deals.csv.gz", args.opponent, args.deals)
    new = scores(out / "eval_deals.csv.gz", args.opponent, args.deals)
    if set(old) != set(new):
        sys.exit(f"{args.run_id}: 비교할 판 목록이 다름 (기록 {len(old)}, 새로 {len(new)})")
    differ = sorted(key for key in old if old[key] != new[key])
    mean = sum(new.values()) / len(new)
    print(f"{args.run_id} vs {args.opponent}, 분배 0~{args.deals - 1} × 좌석 {config['num_players']}, {device}: "
          f"{len(old) - len(differ)}/{len(old)}판 일치, 평균 {mean:.3f} (기록 {sum(old.values()) / len(old):.3f})")
    for deal, seat in differ[:10]:
        print(f"  다름: 분배 {deal} 좌석 {seat}: 기록 {old[deal, seat]}, 새로 {new[deal, seat]}")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
