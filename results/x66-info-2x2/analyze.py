"""2 x 2 판정 (#66, D-138). uv run --locked python results/x66-info-2x2/analyze.py

시드 s마다 같은 (분배, 좌석) 3,000판의 평균으로 Δ_D = D1 − D0, Δ_S = S1 − S0, I = Δ_S − Δ_D, G = S0 − D0를 낸다.
주 추론: 시드 5개 값의 평균과 t 95%(자유도 4). 보조: 분배 ID를 모든 셀·시드에 함께 복원추출하는 부트스트랩 10,000회
(numpy 시드 0, 시드는 고정) 백분위 95%.
"""

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

HERE = Path(__file__).parent
CELLS = ("D0", "D1", "S0", "S1")
SEEDS = range(200, 205)
DELTA = 0.112
T4 = 2.7764451051977987   # t_{0.975, 4}


def deal_means(cell, seed):
    sums = {}
    with (HERE / f"{cell}-s{seed}" / "deals.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            sums.setdefault(int(row["deal_id"]), []).append(int(row["score"]))
    return {deal: sum(v) / len(v) for deal, v in sums.items() if len(v) == 3}


data = {(c, s): deal_means(c, s) for c in CELLS for s in SEEDS}
ids = sorted(set.intersection(*(set(d) for d in data.values())))
arr = {k: np.array([v[i] for i in ids]) for k, v in data.items()}
effects = {
    "delta_direct": lambda m, s: m[("D1", s)] - m[("D0", s)],
    "delta_search": lambda m, s: m[("S1", s)] - m[("S0", s)],
    "interaction": lambda m, s: (m[("S1", s)] - m[("S0", s)]) - (m[("D1", s)] - m[("D0", s)]),
    "search_gain_no_hands": lambda m, s: m[("S0", s)] - m[("D0", s)],
    "search_gain_hands": lambda m, s: m[("S1", s)] - m[("D1", s)],
}
means = {k: float(a.mean()) for k, a in arr.items()}
picks = np.random.default_rng(0).integers(0, len(ids), size=(10_000, len(ids)))
boot = {k: a[picks].mean(1) for k, a in arr.items()}
out = {"deals": len(ids), "games_per_cell_seed": 3 * len(ids), "delta": DELTA,
       "cell_means": {c: {str(s): means[(c, s)] for s in SEEDS} for c in CELLS},
       "cell_mean_over_seeds": {c: mean(means[(c, s)] for s in SEEDS) for c in CELLS}}
for name, f in effects.items():
    per_seed = [f(means, s) for s in SEEDS]
    m, half = mean(per_seed), T4 * stdev(per_seed) / len(per_seed) ** 0.5
    pooled = np.mean([f(boot, s) for s in SEEDS], axis=0)
    out[name] = {"mean": m, "seed_t95": [m - half, m + half], "per_seed": per_seed,
                 "deal_bootstrap95": np.percentile(pooled, [2.5, 97.5]).tolist()}


def verdict_gain(e):
    return "contributes" if e["mean"] > DELTA and e["seed_t95"][0] > 0 else "not shown"


out["verdict"] = {
    "delta_direct": verdict_gain(out["delta_direct"]),
    "delta_search": verdict_gain(out["delta_search"]),
    "interaction": ("larger through search" if out["interaction"]["mean"] > DELTA and out["interaction"]["seed_t95"][0] > 0
                    else "larger through direct selection"
                    if out["interaction"]["mean"] < -DELTA and out["interaction"]["seed_t95"][1] < 0
                    else "difference not shown"),
}
text = json.dumps(out, indent=2)
(HERE / "summary.json").write_text(text + "\n", encoding="utf-8")
print(text)
