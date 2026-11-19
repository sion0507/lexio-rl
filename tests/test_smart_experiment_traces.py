"""Version regression for experimental traces; this does not declare Smart frozen."""

import json
import gzip
from pathlib import Path

import pytest

from lexio_rl.agents import GreedyAgent
from lexio_rl.evaluation import DEVELOPMENT_SCHEDULE
from lexio_rl.smart_experiments import failure_trace

TRACES = Path(__file__).parents[1] / "results" / "spec2-smart-improvement" / "traces"


@pytest.mark.parametrize("path", sorted(TRACES.glob("*.json.gz")), ids=lambda path: path.stem)
def test_recorded_policy_trajectory_is_reproducible(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        recorded = json.load(source)
    assert failure_trace(recorded["policy"], recorded["deal_id"], recorded["evaluated_seat"]) == recorded


@pytest.mark.parametrize("path", sorted((TRACES.parent / "development_diagnostics").glob("*.json.gz")), ids=lambda path: path.stem)
def test_development_diagnostic_trajectory_is_reproducible(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        recorded = json.load(source)
    assert failure_trace(recorded["policy"], recorded["deal_id"], recorded["evaluated_seat"],
                         schedule=DEVELOPMENT_SCHEDULE, opponent_factory=GreedyAgent) == recorded
