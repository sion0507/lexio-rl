"""1단계 튜닝 결과 정리 (D-86·D-93, #31).

results/S1-*/eval.csv의 최종 평가(공식 평가 분배 3,334개)에서 주 지표(Smart 상대 평균 점수,
정규화 전)를 모아 results/spec4-tuning/에 CSV로 쓰고, 선별 순위·확인 결과·δ(D-35)를 출력한다.

    uv run --locked python scripts/tuning_summary.py
"""

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "spec4-tuning"
METHODS = ["PPO", "MC", "SARSA", "QL"]
OPPONENTS = ["Random", "Greedy", "Smart"]


def load(stage):
    """{(method, config): {seed: {opponent: (mean, std, win_rate)}}}"""
    rows = defaultdict(dict)
    for path in sorted(ROOT.glob(f"results/S1-*-{stage}-s*/eval.csv")):
        run_id = path.parent.name
        _, method, rest = run_id.split("-", 2)
        config, seed = rest.rsplit("-s", 1)
        scores = {r["opponent"]: r for r in csv.DictReader(path.open(encoding="utf-8"))}
        if set(scores) != set(OPPONENTS):
            raise ValueError(f"{path}: 상대 {sorted(scores)}")
        rows[(method, config)][int(seed)] = scores
    return rows


def write(stage, rows):
    out = OUT / f"{stage}_scores.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "config", "seed", "opponent", "rounds", "mean_score", "score_std", "win_rate"])
        for (method, config), seeds in sorted(rows.items()):
            for seed, scores in sorted(seeds.items()):
                for opp in OPPONENTS:
                    r = scores[opp]
                    w.writerow([method, config, seed, opp, r["rounds"], r["mean_score"], r["score_std"], r["win_rate"]])


def smart(scores):
    return float(scores["Smart"]["mean_score"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    screen = load("screen")
    if len(screen) != 20 or any(set(s) != {0, 1} for s in screen.values()):
        raise ValueError(f"선별 결과가 20설정 × 시드 0·1이 아님: {len(screen)}설정")
    write("screen", screen)

    print("## 선별 (Smart 주 지표, 시드 0·1 평균 순)")
    for method in METHODS:
        ranked = sorted(
            ((c, s) for (m, c), s in screen.items() if m == method),
            key=lambda cs: -statistics.mean(smart(v) for v in cs[1].values()),
        )
        for rank, (config, seeds) in enumerate(ranked, 1):
            vals = [smart(seeds[0]), smart(seeds[1])]
            print(f"{method:6}{rank} {config:20}{vals[0]:8.3f}{vals[1]:8.3f}  평균 {statistics.mean(vals):7.3f}")

    # δ = 0.5 × 설정별 시드 간 분산(표본 분산)을 모든 방법·설정에 걸쳐 합친 표준편차 (D-35).
    # 설정마다 자유도가 같으므로(시드 2개 → 1) 합친 분산 = 설정별 분산의 평균.
    pooled_var = statistics.mean(statistics.variance([smart(s[0]), smart(s[1])]) for s in screen.values())
    print(f"\n합친 시드 간 표준편차 {math.sqrt(pooled_var):.4f}, δ = {0.5 * math.sqrt(pooled_var):.4f}")

    confirm = load("confirm")
    if confirm:
        write("confirm", confirm)
        print("\n## 확인 (시드 100, 30,000라운드)")
        for (method, config), seeds in sorted(confirm.items(), key=lambda kv: (METHODS.index(kv[0][0]), -smart(kv[1][100]))):
            s = seeds[100]
            print(f"{method:6}{config:22}" + "".join(f"{o} {float(s[o]['mean_score']):7.3f}  " for o in OPPONENTS))


if __name__ == "__main__":
    main()
