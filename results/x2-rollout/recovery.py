"""수읽기 층 회수율 (#59, D-123). uv run --locked python results/x2-rollout/recovery.py

R_B2 = (b2-n32 − pimc-n32) / (oracle − pimc-n32). 분배별 좌석 3판 합을 단위로, 분배 ID를 세 조건에 함께 복원추출하는
부트스트랩 10,000회(numpy 시드 0), 백분위 95%.
"""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CONDITIONS = ("oracle", "pimc-n32", "b2-n32")


def deal_sums(name: str) -> dict[int, int]:
    sums: dict[int, list[int]] = {}
    with (HERE / name / "deals.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            sums.setdefault(int(row["deal_id"]), []).append(int(row["score"]))
    assert all(len(v) == 3 for v in sums.values()), name
    return {deal: sum(v) for deal, v in sums.items()}


data = {c: deal_sums(c) for c in CONDITIONS}
ids = sorted(set.intersection(*(set(d) for d in data.values())))
oracle, pimc, b2 = (np.array([data[c][i] for i in ids], dtype=float) / 3 for c in CONDITIONS)
picks = np.random.default_rng(0).integers(0, len(ids), size=(10_000, len(ids)))
recovery = (b2[picks].mean(1) - pimc[picks].mean(1)) / (oracle[picks].mean(1) - pimc[picks].mean(1))
low, high = np.percentile(recovery, [2.5, 97.5])
out = {
    "deals": len(ids), "oracle": oracle.mean(), "pimc_n32": pimc.mean(), "b2_n32": b2.mean(),
    "V": oracle.mean() - pimc.mean(), "b2_minus_pimc": b2.mean() - pimc.mean(),
    "b2_minus_pimc_ci": np.percentile(b2[picks].mean(1) - pimc[picks].mean(1), [2.5, 97.5]).tolist(),
    "R_B2": (b2.mean() - pimc.mean()) / (oracle.mean() - pimc.mean()), "R_B2_ci": [low, high],
    "verdict": "recovers part of the information value" if low > 0 else "recovery not shown",
    "below_oracle": bool(high < 1),
}
text = json.dumps(out, indent=2, default=float)
(HERE / "recovery.json").write_text(text + "\n", encoding="utf-8")
print(text)
