import csv
import gzip
from pathlib import Path
from statistics import mean, pstdev

import pytest


@pytest.mark.parametrize("matchup", ["random-v-random", "greedy-v-random", "opponent-3-own-4/smart-v-random"])
def test_recorded_full_evaluation_is_complete_and_summary_is_consistent(matchup):
    folder = Path(__file__).parents[1] / "results" / "spec2-smart-freeze" / matchup
    with gzip.open(folder / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    with (folder / "eval.csv").open(encoding="utf-8", newline="") as source:
        summaries = list(csv.DictReader(source))
    assert len(summaries) == 1
    summary = summaries[0]
    assert [(int(row["deal_id"]), int(row["seat"])) for row in rows] == [
        (deal, seat) for deal in range(3334) for seat in range(3)
    ]
    assert all((row["agent"], row["opponent"]) == (summary["agent"], summary["opponent"]) for row in rows)
    scores = [int(row["score"]) for row in rows]
    assert int(summary["rounds"]) == len(rows) == 10002
    assert float(summary["mean_score"]) == mean(scores)
    assert float(summary["score_std"]) == pstdev(scores)
    assert float(summary["win_rate"]) == sum(int(row["rank"]) == 1 for row in rows) / len(rows)
    elapsed = sum(int(row["decision_time_ns"]) for row in rows)
    decisions = sum(int(row["decision_count"]) for row in rows)
    assert float(summary["decision_time_seconds"]) == elapsed / decisions / 1e9
