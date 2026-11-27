"""1단계 본 실험 비교표·학습 곡선·기본 정책 선정 (D-96·D-104, #32·#33).

results/S1-*-main-s*/의 결과에서 방법별 시드 평균과 시드 단위 95% 신뢰구간(t 분포, aggregate.py와 같음)을
만들어 results/spec4-main/에 CSV로 쓴다. 주 표는 네 방법 시드 200~204(D-104), 처음 계획한 시드 200~202 표도
함께 쓴다. 기본 정책은 D-35 규칙(aggregate.select_base_policy)으로 δ 0.112(D-104)와 사전등록 δ 0.379(D-94)
각각에서 고른다.

    uv run --locked python scripts/stage1_report.py
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

from lexio_rl.experiments.aggregate import confidence_interval, select_base_policy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "spec4-main"
METHODS = {  # 표시 이름: 실행 ID 형식 (비용 순서 D-95, PPO 보조 평가는 마지막)
    "MC Q": "S1-MC-mcq-v4-main-s{}",
    "SARSA": "S1-SARSA-sarsa-v3-main-s{}",
    "Q-learning": "S1-QL-ql-v1-main-s{}",
    "PPO-argmax": "S1-PPO-ppo-ent005-main-s{}",
    "PPO 샘플링 (보조)": "S1-PPO-ppo-sample-main-s{}",
}
SEEDS = (200, 201, 202, 203, 204)  # D-104
FIRST_SEEDS = (200, 201, 202)      # D-96
COST_ORDER = ("MC Q", "SARSA", "Q-learning", "PPO-argmax")  # D-95
DELTAS = {"D-104 (본 실험 편차, 주)": 0.112, "D-94 (선별 편차, 사전등록)": 0.379}
OPPONENTS = ("Smart", "Greedy", "Random")


def read(path):
    return list(csv.DictReader(path.open(encoding="utf-8")))


def final_rows(run_pattern, seeds):
    """{opponent: [eval.csv 행(시드 순)]}"""
    by_opp = defaultdict(list)
    for seed in seeds:
        rows = {r["opponent"]: r for r in read(ROOT / "results" / run_pattern.format(seed) / "eval.csv")}
        for opp in OPPONENTS:
            by_opp[opp].append(rows[opp])
    return by_opp


def table(name, pattern, seeds):
    out = []
    for opp, rows in final_rows(pattern, seeds).items():
        score = confidence_interval([float(r["mean_score"]) for r in rows])
        win = confidence_interval([float(r["win_rate"]) for r in rows])
        out.append({
            "method": name, "opponent": opp, "seeds": ";".join(map(str, seeds)),
            "mean_score": f"{score.mean:.4f}", "seed_std": f"{score.std:.4f}",
            "ci95_low": f"{score.low:.4f}", "ci95_high": f"{score.high:.4f}",
            "win_rate": f"{win.mean:.4f}", "win_rate_ci95_half_width": f"{win.half_width:.4f}",
            "decision_time_ms": f"{1000 * statistics.mean(float(r['decision_time_seconds']) for r in rows):.3f}",
            "seed_scores": ";".join(f"{float(r['mean_score']):.4f}" for r in rows),
        })
    return out


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_table = [row for name, pattern in METHODS.items() for row in table(name, pattern, SEEDS)]
    write("main_table.csv", main_table)
    first_table = [row for name, pattern in METHODS.items() for row in table(name, pattern, FIRST_SEEDS)]
    write("main_table_seeds200-202.csv", first_table)

    selection = []
    for seeds_name, rows in (("200~204", main_table), ("200~202", first_table)):
        means = {r["method"]: float(r["mean_score"]) for r in rows if r["opponent"] == "Smart" and r["method"] in COST_ORDER}
        for delta_name, delta in DELTAS.items():
            chosen, candidates = select_base_policy(means, delta, COST_ORDER)
            best = max(means, key=means.get)
            selection.append({"seeds": seeds_name, "delta": delta_name, "delta_value": delta, "best": best,
                              "best_mean": f"{means[best]:.4f}", "candidates": ";".join(candidates),
                              "chosen": chosen, "chosen_mean": f"{means[chosen]:.4f}",
                              "best_minus_chosen": f"{means[best] - means[chosen]:.4f}"})
    write("base_policy_selection.csv", selection)

    curves = []
    for name, pattern in list(METHODS.items())[:4]:
        points = defaultdict(list)  # (rounds, opponent) → 시드별 점수
        for seed in SEEDS:
            for r in read(ROOT / "results" / pattern.format(seed) / "curve.csv"):
                points[(int(r["rounds"]), r["opponent"])].append(float(r["mean_score"]))
        for (rounds, opp), values in sorted(points.items()):
            if len(values) != len(SEEDS):
                raise ValueError(f"{name} {rounds} {opp}: 시드 {len(values)}개")
            ci = confidence_interval(values)
            curves.append({"method": name, "rounds": rounds, "opponent": opp, "mean_score": f"{ci.mean:.4f}",
                           "ci95_low": f"{ci.low:.4f}", "ci95_high": f"{ci.high:.4f}"})
    write("curves.csv", curves)

    entropy = []
    for seed in SEEDS:
        for r in read(ROOT / "results" / METHODS["PPO-argmax"].format(seed) / "ppo_stats.csv"):
            entropy.append({"seed": seed, **{k: r[k] for k in ("rounds", "update", "entropy", "approx_kl",
                                                              "clip_fraction", "explained_variance")}})
    write("ppo_entropy.csv", entropy)

    for row in main_table:
        if row["opponent"] == "Smart":
            print(f"{row['method']:14} {row['mean_score']:>8} [{row['ci95_low']}, {row['ci95_high']}]  {row['seed_scores']}")
    for row in selection:
        print(f"시드 {row['seeds']}, δ {row['delta_value']}: 후보 {row['candidates']} → {row['chosen']}")


if __name__ == "__main__":
    main()
