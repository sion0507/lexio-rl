"""Verify the archived experiment evidence independently from its report."""

import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median, pstdev, stdev

import pytest

from lexio_rl.smart_experiments import deal_means, load_rows, source_fingerprint
from frozen_reference import validated_module

ROOT = Path(__file__).parents[1] / "results" / "spec2-smart-improvement"


def test_all_archived_comparisons_match_raw_rounds():
    with (ROOT / "comparison.csv").open(encoding="utf-8", newline="") as source:
        comparisons = list(csv.DictReader(source))
    assert len(comparisons) == 24  # 14 development, 5 official, 5 untouched confirmation
    for summary in comparisons:
        phase, policy, opponent = summary["phase"], summary["policy"], summary["opponent"]
        rows = load_rows(ROOT / phase / f"{policy}-v-{opponent}")
        expected_deals = 3334 if phase == "official" else 1000
        assert [(int(row["deal_id"]), int(row["seat"])) for row in rows] == [
            (deal, seat) for deal in range(expected_deals) for seat in range(3)
        ]
        scores = [int(row["score"]) for row in rows]
        values = list(deal_means(rows).values())
        margin = 1.959963984540054 * stdev(values) / sqrt(expected_deals)
        assert int(summary["deals"]) == expected_deals
        assert int(summary["rounds"]) == len(rows)
        assert float(summary["mean_score"]) == mean(scores)
        assert float(summary["score_std"]) == pstdev(scores)
        assert float(summary["median_score"]) == median(scores)
        assert int(summary["worst_score"]) == min(scores)
        assert float(summary["loss_le_50"]) == sum(score <= -50 for score in scores) / len(scores)
        assert float(summary["loss_le_100"]) == sum(score <= -100 for score in scores) / len(scores)
        assert float(summary["win_rate"]) == sum(int(row["rank"]) == 1 for row in rows) / len(rows)
        assert float(summary["ci_low"]) == pytest.approx(mean(values) - margin, abs=1e-12)
        assert float(summary["ci_high"]) == pytest.approx(mean(values) + margin, abs=1e-12)


def test_paired_differences_use_matching_deal_means():
    recorded = json.loads((ROOT / "paired_differences.json").read_text(encoding="utf-8"))
    assert len(recorded) == 16
    for item in recorded:
        actual = deal_means(load_rows(ROOT / "development" / f"{item['policy']}-v-{item['opponent']}"))
        reference = deal_means(load_rows(ROOT / "development" / f"{item['reference']}-v-{item['opponent']}"))
        assert actual.keys() == reference.keys()
        differences = [actual[key] - reference[key] for key in actual]
        margin = 1.959963984540054 * stdev(differences) / sqrt(len(differences))
        assert item["mean"] == mean(differences)
        assert item["ci_low"] == mean(differences) - margin
        assert item["ci_high"] == mean(differences) + margin


def test_selection_source_lock_and_approval_boundary_are_preserved():
    selection = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
    initial = json.loads((ROOT / "selection_initial.json").read_text(encoding="utf-8"))
    final = json.loads((ROOT / "final_validation.json").read_text(encoding="utf-8"))
    assert initial["selected"] is None
    assert selection["selected"] == final["selected"] == "D"
    # Historical evidence remains bound to its original sources, not the approved refactor.
    assert selection["source_fingerprint"] == final["source_fingerprint"] == validated_module("smart_experiments").source_fingerprint()
    assert source_fingerprint() != final["source_fingerprint"]
    assert final["frozen"] is False and final["approval_required"] is True
    assert final["official_not_pristine_holdout"] is True
    assert final["retuned_after_final"] is False
    for phase in ("official", "confirmation"):
        results = {(row["policy"], row["opponent"]): row for row in final["results"] if row["phase"] == phase}
        expected = (
            results["D", "Random"]["mean_score"] > results["Random", "Random"]["mean_score"]
            and results["Greedy", "Random"]["mean_score"] > results["Random", "Random"]["mean_score"]
            and results["D", "Greedy"]["ci_low"] > 0
            and ("Greedy", "D") in results
        )
        assert final[f"{phase}_passed"] == expected
