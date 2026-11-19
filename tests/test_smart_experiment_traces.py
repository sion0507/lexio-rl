"""Version regression for experimental traces; this does not declare Smart frozen."""

import json
from pathlib import Path

import pytest

from lexio_rl.smart_experiments import failure_trace

TRACES = Path(__file__).parents[1] / "results" / "spec2-smart-improvement" / "traces"


@pytest.mark.parametrize("path", sorted(TRACES.glob("*.json")), ids=lambda path: path.stem)
def test_recorded_policy_trajectory_is_reproducible(path):
    recorded = json.loads(path.read_text(encoding="utf-8"))
    assert failure_trace(recorded["policy"], recorded["deal_id"], recorded["evaluated_seat"]) == recorded
