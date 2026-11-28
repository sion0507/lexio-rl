"""스펙 7 B4 수읽기 결과와 H3 판정 (D-128). uv run --locked python results/spec7-b4/analyze.py

- 조건별 Smart 평균(10,002판)과 분배·좌석 짝지은 차이(평균 ± 1.96 × 표준오차, 판 단위).
- S = B4 − B4-B2(탐색 쪽 결합 분포의 몫), I = B3 − B2(입력 쪽, 시드 평균 Welch 95%).
- 보조 τ: 수읽기 비율(search.csv), 점수, 결정 시간.
"""

import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {"B4": "S2-B4-s2-b4-s200", "B4-B2": "S2-B4-s2-b4-b2-s200", "B4-PIMC": "S2-B4-s2-b4-pimc-s200",
              "B4-tau0.3": "S2-B4-s2-b4-tau03-s200", "B4-tau0.5": "S2-B4-s2-b4-tau05-s200",
              "B3 (s200, 수읽기 없음)": "S2-B3-s2-b3-s200"}


def games(run):
    with gzip.open(ROOT / run / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as file:
        return {(int(r["deal_id"]), int(r["seat"])): int(r["score"]) for r in csv.DictReader(file) if r["opponent"] == "Smart"}


def smart_row(run):
    with (ROOT / run / "eval.csv").open(encoding="utf-8", newline="") as file:
        return next(r for r in csv.DictReader(file) if r["opponent"] == "Smart")


def paired(a, b):
    keys = sorted(set(a) & set(b))
    diffs = [a[k] - b[k] for k in keys]
    half = 1.959963984540054 * stdev(diffs) / math.sqrt(len(diffs))
    return {"n": len(keys), "diff": mean(diffs), "low": mean(diffs) - half, "high": mean(diffs) + half}


def welch(a, b):
    from lexio_rl.experiments.stage2_tables import welch_difference   # 2단계 표와 같은 Welch 구간
    d = welch_difference(a, b)
    return {"diff": d.estimate, "low": d.low, "high": d.high, "df": d.df}


data = {name: games(run) for name, run in CONDITIONS.items() if (ROOT / run / "eval_deals.csv.gz").exists()}
out = {"conditions": {}}
for name, run in CONDITIONS.items():
    if name not in data:
        continue
    row = smart_row(run)
    entry = {"run": run, "games": len(data[name]), "mean": mean(data[name].values()),
             "win_rate": float(row["win_rate"]), "decision_seconds": float(row["decision_time_seconds"])}
    search = ROOT / run / "search.csv"
    if search.exists():
        with search.open(encoding="utf-8", newline="") as file:
            entry.update({k: float(v) for k, v in next(csv.DictReader(file)).items()})
    out["conditions"][name] = entry
pairs = [("B4", "B4-B2"), ("B4", "B4-PIMC"), ("B4-B2", "B4-PIMC"), ("B4", "B3 (s200, 수읽기 없음)"),
         ("B4-tau0.3", "B4"), ("B4-tau0.5", "B4")]
out["paired"] = {f"{a} − {b}": paired(data[a], data[b]) for a, b in pairs if a in data and b in data}
b3 = [float(smart_row(f"S2-B3-s2-b3-s{s}")["mean_score"]) for s in (200, 201, 202)]
b2 = [float(smart_row(f"S2-B2-s2-b2-s{s}")["mean_score"]) for s in (200, 201, 202, 203, 204)]
out["I = B3 − B2 (Welch)"] = {**welch(b3, b2), "B3_seeds": b3, "B2_seeds": b2}
S = out["paired"]["B4 − B4-B2"]
I = out["I = B3 − B2 (Welch)"]
if S["low"] > 0 and S["diff"] > I["diff"]:
    verdict = "H3 성립"
elif S["low"] <= 0 <= S["high"]:
    verdict = "H3 불성립: 구간이 0을 포함 (타일별 독립 분류 확률로 충분)"
else:
    verdict = "탐색 쪽이 더 크지 않음" if S["diff"] <= I["diff"] else "판정 밖: S의 구간 상한 < 0"
out["H3"] = {"S": S["diff"], "S_ci": [S["low"], S["high"]], "I": I["diff"], "I_ci": [I["low"], I["high"]], "verdict": verdict}
fit = ROOT / "S2-VF-s2-full-value-s200" / "value_fit.csv"
if fit.exists():
    with fit.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    best = min(rows, key=lambda r: float(r["val_mse"]))
    out["value_net"] = {k: float(v) for k, v in best.items()}
text = json.dumps(out, ensure_ascii=False, indent=2)
(Path(__file__).parent / "summary.json").write_text(text + "\n", encoding="utf-8")
print(text)
