import csv
import gzip
import json
from math import sqrt
from statistics import mean, stdev
from types import SimpleNamespace

import pytest

from lexio_rl import freeze_smart
from lexio_rl.agents import GreedyAgent, RandomAgent
from lexio_rl._legacy_agents import SmartAgent


def write_deals(folder, scores):
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "eval_deals.csv.gz", "wt", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["deal_id", "score"])
        writer.writeheader()
        for deal_id, rotations in enumerate(scores):
            for score in rotations:
                writer.writerow({"deal_id": deal_id, "score": score})


def test_interval_uses_deals_as_independent_units(tmp_path):
    scores = [(0, 3, 6), (6, 9, 12), (-3, 0, 3)]
    write_deals(tmp_path, scores)
    interval = freeze_smart.deal_confidence_interval(tmp_path)
    values = [mean(row) for row in scores]
    margin = 1.959963984540054 * stdev(values) / sqrt(3)
    assert interval == {"deals": 3, "mean": mean(values), "ci_low": mean(values) - margin, "ci_high": mean(values) + margin}


def test_interval_rejects_incomplete_rotations(tmp_path):
    write_deals(tmp_path, [(1, 2, 3), (4, 5)])
    with pytest.raises(ValueError, match="complete"):
        freeze_smart.deal_confidence_interval(tmp_path)


def install_matchups(monkeypatch, *, passing=(3, 4), greedy_ok=True, smart_ok=True):
    calls = []

    def fake_evaluate(factory, opponents, folder, *, num_deals):
        bot, opponent = factory(), opponents[0]()
        calls.append((bot, opponent))
        if isinstance(opponent, RandomAgent):
            center = 0 if isinstance(bot, RandomAgent) else (5 if greedy_ok else -5) if isinstance(bot, GreedyAgent) else (6 if smart_ok else -6)
        else:
            selected = bot if isinstance(bot, SmartAgent) else opponent
            center = 10 if (selected.opponent_threshold, selected.own_threshold) == passing else -10
        write_deals(folder, [(center, center, center)] * num_deals)
        return (SimpleNamespace(mean_score=center),)

    monkeypatch.setattr(freeze_smart, "evaluate", fake_evaluate)
    monkeypatch.setattr(freeze_smart, "smart_trace", lambda *args: [])
    return calls


def test_default_pass_stops_search_and_records_both_compositions(tmp_path, monkeypatch):
    calls = install_matchups(monkeypatch)
    report = freeze_smart.run_freeze(tmp_path)
    assert report["frozen"] is True
    assert report["selected"] == {"opponent_threshold": 3, "own_threshold": 4}
    assert len(report["attempts"]) == 1
    assert len(calls) == 5
    assert isinstance(calls[-2][0], SmartAgent) and isinstance(calls[-2][1], GreedyAgent)
    assert isinstance(calls[-1][0], GreedyAgent) and isinstance(calls[-1][1], SmartAgent)
    assert json.loads((tmp_path / "validation.json").read_text()) == report


def test_threshold_search_follows_predeclared_order_and_smoke_does_not_freeze(tmp_path, monkeypatch):
    install_matchups(monkeypatch, passing=(2, 4))
    report = freeze_smart.run_freeze(tmp_path, 2)
    assert [(row["opponent_threshold"], row["own_threshold"]) for row in report["attempts"]] == [(3, 4), (2, 3), (2, 4)]
    assert report["frozen"] is False


@pytest.mark.parametrize("kwargs", [{"greedy_ok": False}, {"smart_ok": False}, {"passing": None}])
def test_failed_gates_never_freeze(tmp_path, monkeypatch, kwargs):
    install_matchups(monkeypatch, **kwargs)
    report = freeze_smart.run_freeze(tmp_path, 2)
    assert report["frozen"] is False
    assert "failure" in report
    assert not (tmp_path / "smart_trace.json").exists()
    if kwargs.get("passing", True) is None:
        assert len(report["attempts"]) == 9
