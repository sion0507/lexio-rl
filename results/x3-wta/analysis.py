"""#64 (D-133): information value under the two settlement rules, deal-bootstrap intervals.

    uv run --locked python results/x3-wta/analysis.py                                  # 예비: 500분배, pimc-n32
    uv run --locked python results/x3-wta/analysis.py --folder full --deals 3334 --pimc pimc-n128   # 본 실행 (D-136)

Rule folders: wta (WTA B0 s200, winner_take_all), lexio (B0 s200, lexio), cross (B0 s200, winner_take_all; reference).
Bootstrap: 10,000 resamples of the 500 deal IDs (each deal = its 3 seats), numpy seed 0, same IDs for every
rule and condition, sigma recomputed per resample, 95% percentile intervals.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
SEATS, RESAMPLES = 3, 10_000
DEALS = 500                      # set from --deals in main()
B0 = {"wta": "X3-WTA-x3-wta-b0-s200", "lexio": "S1-PPO-ppo-ent005-main-s200"}


def per_deal(rows):
    """(score sum, score² sum, win count) per deal ID, after checking every deal has all seats."""
    out = np.zeros((3, DEALS))
    seen = set()
    for r in rows:
        d, s, score, win = int(r["deal_id"]), int(r["seat"]), int(r["score"]), int(r["rank"]) == 1
        if d < DEALS:
            seen.add((d, s))
            out[:, d] += (score, score * score, win)
    if len(seen) != DEALS * SEATS:
        raise ValueError(f"expected {DEALS * SEATS} games, found {len(seen)}")
    return out


def rollout(folder, rule, condition):
    with (folder / rule / condition / "deals.csv").open(encoding="utf-8", newline="") as file:
        return per_deal(csv.DictReader(file))


def standalone(run):
    with gzip.open(RESULTS / run / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as file:
        return per_deal(r for r in csv.DictReader(file) if r["opponent"] == "Smart")


def stats(data, idx):
    """Mean score, win rate and population SD over the games of the resampled deals; idx: (B, DEALS)."""
    games = idx.shape[1] * SEATS
    total, square, wins = (data[k][idx].sum(axis=1) / games for k in range(3))
    return total, wins, np.sqrt(square - total ** 2)


def main():
    global DEALS
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="", help="results/x3-wta 아래 폴더 (본 실행: full)")
    parser.add_argument("--deals", type=int, default=500)
    parser.add_argument("--pimc", default="pimc-n32")
    args = parser.parse_args()
    DEALS, folder, pimc = args.deals, HERE / args.folder, args.pimc
    rng = np.random.default_rng(0)
    idx = np.vstack([np.arange(DEALS)[None], rng.integers(0, DEALS, (RESAMPLES, DEALS))])   # row 0 = observed
    rules = {rule: {c: stats(rollout(folder, rule, c), idx) for c in ("oracle", pimc)}
             for rule in ("wta", "lexio", "cross") if (folder / rule / pimc / "deals.csv").exists()}
    sigma = {rule: stats(standalone(run), idx) for rule, run in B0.items()}
    quantities = {}
    for rule, c in rules.items():
        quantities[f"mean_oracle_{rule}"], quantities[f"win_oracle_{rule}"] = c["oracle"][:2]
        quantities[f"mean_pimc_{rule}"], quantities[f"win_pimc_{rule}"] = c[pimc][:2]
        quantities[f"V_{rule}"] = c["oracle"][0] - c[pimc][0]
        quantities[f"W_{rule}"] = c["oracle"][1] - c[pimc][1]
        if rule in sigma:
            quantities[f"mean_b0_{rule}"], quantities[f"win_b0_{rule}"], quantities[f"sigma_b0_{rule}"] = sigma[rule]
            quantities[f"Vnorm_{rule}"] = quantities[f"V_{rule}"] / sigma[rule][2]
    if {"wta", "lexio"} <= set(rules):
        quantities["W_wta - W_lexio"] = quantities["W_wta"] - quantities["W_lexio"]          # primary (D-135)
        quantities["Vnorm_wta - Vnorm_lexio"] = quantities["Vnorm_wta"] - quantities["Vnorm_lexio"]
        quantities["V_wta - V_lexio"] = quantities["V_wta"] - quantities["V_lexio"]
    if {"cross", "lexio", "wta"} <= set(rules):                                          # reference only
        quantities["W_cross - W_lexio (settlement, same policy)"] = quantities["W_cross"] - quantities["W_lexio"]
        quantities["W_wta - W_cross (policy, same settlement)"] = quantities["W_wta"] - quantities["W_cross"]
    summary = {name: {"estimate": float(v[0]), "ci95": [float(x) for x in np.percentile(v[1:], [2.5, 97.5])]}
               for name, v in quantities.items()}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, s in summary.items():
        print(f"{name:45} {s['estimate']:+.4f}  [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
