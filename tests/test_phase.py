"""Spec 5-3 (#43): fixed phase cells and phase.csv from the harness decision observer (D-50)."""
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lexio_rl import ActionKind, LexioEnv
from lexio_rl.agents import GreedyAgent, RandomAgent
from lexio_rl.evaluation import evaluate
from lexio_rl.phase import (
    MIN_TILE_BUCKETS,
    PHASE_CELLS,
    PHASE_COLUMNS,
    SITUATIONS,
    PhaseObserver,
    phase_cell,
)

P = ActionKind.PASS


def read(path: Path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_forty_cells_in_fixed_order():
    assert MIN_TILE_BUCKETS == ("1", "2-3", "4-6", "7+")
    assert SITUATIONS == ("lead", "floor1", "floor2", "floor3", "floor5")
    assert len(PHASE_CELLS) == len(set(PHASE_CELLS)) == 40
    assert PHASE_CELLS[0] == ("1", "lead", "yes") and PHASE_CELLS[-1] == ("7+", "floor5", "no")


def test_cell_of_hand_built_states():
    env = LexioEnv()
    env.reset(3, hands=(tuple(range(0, 12)), tuple(range(12, 24)), tuple(range(24, 36))))
    # Opening: seat 0 leads holding tile 0 (a 1); both opponents hold 12.
    assert phase_cell(env.observe()) == ("7+", "lead", "yes")
    # Seat 1 faces a pair, holds no 1 or 2; its opponents hold 12 (seat 2) and 10 (seat 0).
    env.step(next(a for a in env.legal_actions() if a.tiles == (8, 9)))
    observation = env.observe()
    assert phase_cell(observation) == ("7+", "floor2", "no")
    # The same decision with other counts and hands (fields set directly on the observation).
    def variant(counts, hand_tiles, floor_tiles=None):
        hand = np.zeros(60, dtype=np.int8)
        hand[list(hand_tiles)] = 1
        changes = dict(opponent_remaining_counts=np.asarray(counts, dtype=np.int8), hand=hand)
        if floor_tiles is not None:
            floor = np.zeros(60, dtype=np.int8)
            floor[list(floor_tiles)] = 1
            changes["floor_tiles"] = floor
        return phase_cell(replace(observation, **changes))
    assert variant((5, 1, 0, 0), (4, 30)) == ("1", "floor2", "yes")        # a 2 in hand
    assert variant((3, 9, 0, 0), (0,)) == ("2-3", "floor2", "yes")         # a 1 in hand
    assert variant((2, 2, 0, 0), (35,), (8, 9, 10)) == ("2-3", "floor3", "no")
    assert variant((6, 4, 0, 0), (20,), (8, 12, 16, 20, 24)) == ("4-6", "floor5", "no")
    assert variant((7, 8, 0, 0), (20,), (8,)) == ("7+", "floor1", "no")
    # Missing seats (zero counts beyond the opponent mask) never lower the minimum.
    assert variant((7, 8, 0, 0), (20,))[0] == "7+"


def test_min_bucket_boundaries():
    from lexio_rl.phase import min_tile_bucket
    assert [min_tile_bucket(n) for n in (1, 2, 3, 4, 6, 7, 12)] == ["1", "2-3", "2-3", "4-6", "4-6", "7+", "7+"]
    with pytest.raises(ValueError):
        min_tile_bucket(0)


class FirstAgent:
    name = "First"

    def select_action(self, observation, legal_actions, rng):
        return legal_actions[0]


def fake_oracle_rule(legal_actions, true_hands, seat):
    """A fixed rule on actual hands: if an opponent holds <= 3 tiles, play the last legal action."""
    others = [len(hand) for s, hand in enumerate(true_hands) if s != seat]
    return legal_actions[-1] if min(others) <= 3 else legal_actions[0]


class FakeOracle:
    name = "FakeOracle"
    privileged = True

    def select_action(self, observation, legal_actions, rng, *, true_hands):
        return fake_oracle_rule(legal_actions, true_hands, observation.seat)


def expected_cell(record):
    """Independent cell from the actual state (true hands), not from the observation."""
    sizes = [len(hand) for s, hand in enumerate(record.true_hands) if s != record.seat]
    smallest = min(sizes)
    bucket = "1" if smallest == 1 else "2-3" if smallest <= 3 else "4-6" if smallest <= 6 else "7+"
    if record.observation.is_leading:
        situation = "lead"
    else:
        situation = f"floor{int(record.observation.floor_tiles.sum())}"
    mine = record.true_hands[record.seat]
    return bucket, situation, "yes" if any(tile < 8 for tile in mine) else "no"


def test_phase_csv_counts_rates_and_agreement_by_hand(tmp_path):
    seen = []

    def reference(record):
        return fake_oracle_rule(record.legal_actions, record.true_hands, record.seat)

    observer = PhaseObserver(reference)

    def recording(record):
        seen.append(record)
        observer(record)

    evaluate(FirstAgent, [RandomAgent, GreedyAgent], tmp_path, num_deals=3, observer=recording)
    observer.write(tmp_path / "phase.csv")
    rows = read(tmp_path / "phase.csv")
    assert list(rows[0]) == list(PHASE_COLUMNS)
    assert len(rows) == 2 * 40
    assert [(r["opponent"], r["min_opponent_tiles"], r["situation"], r["has_one_or_two"]) for r in rows] == [
        (opponent, *cell) for opponent in ("Random", "Greedy") for cell in PHASE_CELLS]

    totals = {}
    for record in seen:
        key = (record.opponent, *expected_cell(record))
        counts = totals.setdefault(key, [0, 0, 0, 0, 0])
        counts[0] += 1
        counts[1] += record.action.kind == P
        counts[2] += any(tile < 8 for tile in record.action.tiles)
        counts[3] += record.action == reference(record)
        counts[4] += any(tile < 8 for action in record.legal_actions for tile in action.tiles)
    assert sum(int(r["decisions"]) for r in rows) == len(seen)
    for row in rows:
        key = (row["opponent"], row["min_opponent_tiles"], row["situation"], row["has_one_or_two"])
        decisions, passes, one_two, agree, legal = totals.get(key, [0, 0, 0, 0, 0])
        assert row["agent"] == "First" and int(row["decisions"]) == decisions
        assert int(row["one_two_legal_decisions"]) == legal
        if decisions == 0:
            assert row["pass_rate"] == row["one_two_rate"] == row["oracle_agreement"] == ""
            assert row["one_two_when_legal_rate"] == ""
            continue
        if legal:
            assert float(row["one_two_when_legal_rate"]) == one_two / legal
        else:
            assert row["one_two_when_legal_rate"] == "" and one_two == 0
        assert row["pass_rate"] == ("" if row["situation"] == "lead" else repr(passes / decisions))
        assert float(row["one_two_rate"]) == one_two / decisions
        assert float(row["oracle_agreement"]) == agree / decisions
    # The rule plays the last action when someone is low: agreement differs between buckets.
    low = [r for r in rows if r["min_opponent_tiles"] in ("1", "2-3") and int(r["decisions"])]
    assert low


def test_privileged_fake_oracle_agrees_with_its_own_rule(tmp_path):
    def reference(record):
        return fake_oracle_rule(record.legal_actions, record.true_hands, record.seat)

    observer = PhaseObserver(reference)
    evaluate(FakeOracle, [RandomAgent], tmp_path, num_deals=2, observer=observer)
    observer.write(tmp_path / "phase.csv")
    rows = [r for r in read(tmp_path / "phase.csv") if int(r["decisions"])]
    assert rows and all(r["agent"] == "FakeOracle" and float(r["oracle_agreement"]) == 1.0 for r in rows)


def test_without_reference_agreement_is_blank(tmp_path):
    observer = PhaseObserver(None)
    evaluate(FirstAgent, [RandomAgent], tmp_path, num_deals=1, observer=observer)
    observer.write(tmp_path / "phase.csv")
    assert all(r["oracle_agreement"] == "" for r in read(tmp_path / "phase.csv"))
