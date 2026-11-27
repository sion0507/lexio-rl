"""Spec 5-2 (#42): B1 rule features from my observation and the public history only.

Expected values are worked out by hand from the scenario hands (docs/spec/03-belief.md 3절).
Layout: U 60 | unseen per number 15 | opponent remaining 4 | pass record 4 x 4
(opponent-major, sizes 1/2/3/5) | U beats floor per size 4 | unseen 2s, unseen 1s.
"""
import numpy as np
import pytest

from lexio_rl import ActionKind, LexioEnv, PublicHistory, PublicMove
from lexio_rl.belief import (
    B1_DIM,
    baseline_owner_probabilities,
    b1_features,
    oracle_features,
    true_owners,
    unseen_tiles,
)

P = ActionKind.PASS


def move(seat, kind, *tiles):
    return PublicMove(seat, kind, tuple(tiles))


def split(features):
    assert features.shape == (B1_DIM,) == (101,)
    assert features.dtype == np.float32
    parts = np.split(features, np.cumsum([60, 15, 4, 16, 4]))
    unseen, per_number, remaining, passes, beats, two_one = parts
    return unseen, per_number, remaining, passes.reshape(4, 4), beats, two_one


# Scenario A (3 players). Seat 0 leads single 3; seat 1 passes; seat 2 plays single 5;
# seat 0 and seat 1 pass (floor resets); seat 2 leads pair 7; seat 0 passes; seat 1 plays
# pair 9; seat 2 passes. Seat 0 is to act facing pair 9.
SEAT0 = (0, 9, 10, 12, 13, 14, 16, 18, 20, 21, 22)
SEAT1 = (1, 2, 4, 5, 11, 15, 19, 23, 27, 28)
SEAT2 = (3, 6, 7, 25, 29, 30, 31, 34, 35)
MOVES_A = (
    move(0, ActionKind.SINGLE, 8), move(1, P), move(2, ActionKind.SINGLE, 17),
    move(0, P), move(1, P),
    move(2, ActionKind.PAIR, 24, 26), move(0, P), move(1, ActionKind.PAIR, 32, 33), move(2, P),
)


def scenario_a():
    env = LexioEnv.from_sample(PublicHistory(3, 0, MOVES_A), (SEAT0, SEAT1, SEAT2))
    assert env.current_player == 0
    return env


def test_scenario_a_seat0_hand_computed_features():
    env = scenario_a()
    observation, history = env.observe(), env.public_history()
    unseen, per_number, remaining, passes, beats, two_one = split(b1_features(observation, history))

    # U = tiles of the 3-player deck (0..35) - my hand - played (8,17,24,26,32,33) = seat 1 + seat 2.
    expected_u = np.zeros(60)
    expected_u[[1, 2, 3, 4, 5, 6, 7, 11, 15, 19, 23, 25, 27, 28, 29, 30, 31, 34, 35]] = 1
    assert (unseen == expected_u).all()
    assert (unseen_tiles(observation) == expected_u).all()
    # Numbers 1..9: 1:{1,2,3} 2:{4..7} 3:{11} 4:{15} 5:{19} 6:{23} 7:{25,27} 8:{28..31} 9:{34,35}
    assert per_number.tolist() == [3, 4, 1, 1, 1, 1, 2, 4, 2, 0, 0, 0, 0, 0, 0]
    assert remaining.tolist() == [10, 9, 0, 0]        # next seat (1) first, then seat 2; no 4th/5th seat
    # Seat 1 passed on single 3 (rank 1/15) and single 5 (3/15): the lowest is 1/15.
    # Seat 2 passed on pair 9 (number rank 7 of 15). Missing seats stay zero.
    expected_passes = np.zeros((4, 4), dtype=np.float32)
    expected_passes[0, 0] = np.float32(1 / 15)
    expected_passes[1, 1] = np.float32(7 / 15)
    assert np.array_equal(passes, expected_passes)
    # Floor is a pair: only the pair cell is computed; U holds a higher 9 pair (34, 35) and 1/2 pairs.
    assert beats.tolist() == [0, 1, 0, 0]
    assert two_one.tolist() == [4, 3]                  # unseen 2s, unseen 1s


def test_scenario_a_seat1_uses_its_own_opponent_order():
    env = scenario_a()
    env.step(next(a for a in env.legal_actions() if a.kind == P))   # seat 0 passes: floor resets, seat 1 leads
    observation, history = env.observe(), env.public_history()
    assert observation.seat == 1 and observation.is_leading
    unseen, per_number, remaining, passes, beats, two_one = split(b1_features(observation, history))
    assert int(unseen.sum()) == 20                     # seat 0 (11) + seat 2 (9)
    assert remaining.tolist() == [9, 11, 0, 0]         # seat 2 is next after seat 1, then seat 0
    expected = np.zeros((4, 4), dtype=np.float32)
    expected[0, 1] = np.float32(7 / 15)                # seat 2: pair 9
    expected[1, 0] = np.float32(3 / 15)                # seat 0: single 5 (seat 0 never passed single 3)
    expected[1, 1] = np.float32(5 / 15)                # seat 0: pair 7 then pair 9 -> lowest pair 7
    assert np.array_equal(passes, expected)
    assert beats.tolist() == [0, 0, 0, 0]              # leading: every cell is zero
    # seat 1 holds 4, 5 (2s) and 1, 2 (1s): unseen 2s = 6, 7; unseen 1s = 0, 3.
    assert two_one.tolist() == [2, 2]


# Scenario B: five-tile passes. Seat 0 leads full house 3-3-3-4-4; both pass; seat 0
# leads straight 4-5-6-7-8; both pass; seat 0 leads again holding a 1 and a 2.
SEAT1_B = (1, 2, 3, 5, 6, 7, 11, 15, 17, 18, 19, 21)
SEAT2_B = (22, 23, 25, 26, 27, 29, 30, 31, 32, 33, 34, 35)
MOVES_B = (
    move(0, ActionKind.FULL_HOUSE, 8, 9, 10, 12, 13), move(1, P), move(2, P),
    move(0, ActionKind.STRAIGHT, 14, 16, 20, 24, 28), move(1, P), move(2, P),
)


def test_five_tile_pass_records_use_kind_then_rank_ordinal():
    env = LexioEnv.from_sample(PublicHistory(3, 0, MOVES_B), ((0, 4), SEAT1_B, SEAT2_B))
    observation, history = env.observe(), env.public_history()
    assert observation.seat == 0 and observation.is_leading
    unseen, per_number, remaining, passes, beats, two_one = split(b1_features(observation, history))
    # Ordinal = (five-tile kind order: straight 0 .. straight flush 4) x 15 + number rank (1..15).
    # Full house of 3s: 2 x 15 + 1 = 31; straight topped by 8: 0 x 15 + 6 = 6. Max ordinal 75.
    expected = np.zeros((4, 4), dtype=np.float32)
    expected[0, 3] = expected[1, 3] = np.float32(6 / 75)
    assert np.array_equal(passes, expected)
    assert remaining.tolist() == [12, 12, 0, 0]
    assert beats.tolist() == [0, 0, 0, 0]
    assert int(unseen.sum()) == 24 and unseen[[0, 4]].sum() == 0     # my own 1 and 2 are not unseen
    assert two_one.tolist() == [3, 3]


def test_five_tile_floor_beats_only_its_own_cell():
    # Seat 0 leads the straight 3-4-5-6-7; seat 1 is to act. U (seat 0 + seat 2) holds 4-5-6-7-8.
    seat0 = (0, 1, 2, 3, 4, 5, 6)
    seat1 = (7, 11, 15, 19, 23, 27, 31, 32, 33, 34, 35, 30)
    rest = sorted(set(range(36)) - set(seat0) - set(seat1) - {8, 13, 16, 20, 24})
    env = LexioEnv.from_sample(
        PublicHistory(3, 0, (move(0, ActionKind.STRAIGHT, 8, 13, 16, 20, 24),)), (seat0, seat1, rest))
    observation = env.observe()
    assert observation.seat == 1
    *_, beats, _ = split(b1_features(observation, env.public_history()))
    assert beats.tolist() == [0, 0, 0, 1]


def test_no_unseen_combination_beats_the_floor():
    # Seat 0 leads the single 2 of the highest suit; nothing unseen beats it.
    seat0 = tuple(t for t in range(12) if t != 7) + (7,)
    seat1 = tuple(range(12, 24))
    seat2 = tuple(range(24, 36))
    initial = (tuple(sorted(seat0)), seat1, seat2)
    env = LexioEnv()
    env.reset(3, hands=initial)
    env.step(next(a for a in env.legal_actions() if a.tiles == (7,)))
    observation = env.observe()
    *_, beats, _ = split(b1_features(observation, env.public_history()))
    assert beats.tolist() == [0, 0, 0, 0]


def test_features_never_depend_on_hidden_hands():
    env = scenario_a()
    observation, history = env.observe(), env.public_history()
    # Same public history, a different split of the unseen tiles between seat 1 and seat 2.
    pool = sorted(SEAT1 + SEAT2)
    alternative = LexioEnv.from_sample(history, (SEAT0, tuple(pool[:10]), tuple(pool[10:])))
    assert np.array_equal(b1_features(alternative.observe(), alternative.public_history()),
                          b1_features(observation, history))


def test_baseline_owner_probability_is_remaining_share():
    env = scenario_a()
    observation = env.observe()
    probabilities = baseline_owner_probabilities(observation)
    assert probabilities.shape == (60, 4)
    u = unseen_tiles(observation).astype(bool)
    assert np.allclose(probabilities[u, 0], 10 / 19) and np.allclose(probabilities[u, 1], 9 / 19)
    assert (probabilities[~u] == 0).all() and (probabilities[:, 2:] == 0).all()


def test_oracle_features_and_true_owners_follow_opponent_order():
    env = scenario_a()
    observation, hands = env.observe(), env.true_hands()
    oracle = oracle_features(observation, hands)
    assert oracle.shape == (240,)
    slots = oracle.reshape(4, 60)
    assert np.flatnonzero(slots[0]).tolist() == list(SEAT1)
    assert np.flatnonzero(slots[1]).tolist() == list(SEAT2)
    assert not slots[2:].any()
    owners = true_owners(observation, hands)
    assert owners.shape == (60,)
    assert (owners[list(SEAT1)] == 0).all() and (owners[list(SEAT2)] == 1).all()
    assert (owners[list(SEAT0) + [8, 17, 24, 26, 32, 33]] == -1).all()


def test_four_players_fill_three_opponent_slots():
    env = LexioEnv()
    observation = env.reset(4, seed=5)
    features = b1_features(observation, env.public_history())
    unseen, per_number, remaining, passes, beats, two_one = split(features)
    assert int(unseen.sum()) == 52 - 13 and remaining.tolist() == [13, 13, 13, 0]
    assert per_number[13:].sum() == 0 and not passes.any()


def test_mismatched_history_is_rejected():
    env = scenario_a()
    with pytest.raises(ValueError):
        b1_features(env.observe(), PublicHistory(4, 0, ()))


# ---------------------------------------------------------------- accuracy (Spec 5-4)


def fake_belief(observation, history=None):
    """Every unseen tile: 0.75 on the next seat, 0.25 on the one after (3 players)."""
    probabilities = np.zeros((60, 4))
    u = unseen_tiles(observation).astype(bool)
    probabilities[u, 0], probabilities[u, 1] = 0.75, 0.25
    return probabilities


def test_accuracy_of_a_fixed_belief_by_hand():
    from lexio_rl.belief import belief_accuracy

    env = scenario_a()
    log_likelihood, error = belief_accuracy(fake_belief(env.observe()), env.observe(), env.true_hands())
    # Seat 1 holds 10 of the 19 unseen tiles, seat 2 holds 9.
    assert log_likelihood == pytest.approx((10 * np.log(0.75) + 9 * np.log(0.25)) / 19)
    # U per number 1..9 = [3,4,1,1,1,1,2,4,2]; seat 1 = [2,2,1,1,1,1,1,1,0]; seat 2 = [1,2,0,0,0,0,1,3,2].
    # Slot 0: |2.25-2|+|3-2|+4*|.75-1|+|1.5-1|+|3-1|+|1.5-0| = 6.25; slot 1 likewise 6.25.
    assert error == pytest.approx(6.25)


def test_baseline_accuracy_matches_its_definition():
    from lexio_rl.belief import belief_accuracy

    env = scenario_a()
    log_likelihood, _ = belief_accuracy(baseline_owner_probabilities(env.observe()), env.observe(),
                                        env.true_hands())
    assert log_likelihood == pytest.approx((10 * np.log(10 / 19) + 9 * np.log(9 / 19)) / 19)


def test_smart_context_rows_from_harness_records(tmp_path):
    import csv

    from lexio_rl.agents import RandomAgent, SmartAgent
    from lexio_rl.belief import belief_accuracy
    from lexio_rl.belief_metrics import BELIEF_COLUMNS, BeliefAccuracy
    from lexio_rl.evaluation import evaluate
    from lexio_rl.phase import PHASE_CELLS, phase_cell

    accuracy = BeliefAccuracy({"fake": fake_belief})
    records = []

    def observer(record):
        if record.opponent == "Smart":
            records.append(record)
            accuracy.add("smart", record.agent, record.observation, record.public_history, record.true_hands)

    evaluate(RandomAgent, [RandomAgent, SmartAgent], tmp_path, num_deals=2, observer=observer)
    accuracy.write(tmp_path / "belief.csv")
    with (tmp_path / "belief.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    assert list(rows[0]) == list(BELIEF_COLUMNS)
    assert len(rows) == 2 * 1 * 41
    smart_all = next(r for r in rows if r["context"] == "smart" and r["situation"] == "all")
    values = [belief_accuracy(fake_belief(r.observation), r.observation, r.true_hands) for r in records]
    assert int(smart_all["decisions"]) == len(records) > 0
    assert float(smart_all["tile_log_likelihood"]) == pytest.approx(np.mean([v[0] for v in values]))
    assert float(smart_all["count_error"]) == pytest.approx(np.mean([v[1] for v in values]))
    cells = [r for r in rows if r["context"] == "smart" and r["situation"] != "all"]
    assert [(r["min_opponent_tiles"], r["situation"], r["has_one_or_two"]) for r in cells] == list(PHASE_CELLS)
    assert sum(int(r["decisions"]) for r in cells) == len(records)
    for row in cells:
        mine = [v for r, v in zip(records, values) if phase_cell(r.observation) == (
            row["min_opponent_tiles"], row["situation"], row["has_one_or_two"])]
        if mine:
            assert float(row["tile_log_likelihood"]) == pytest.approx(np.mean([v[0] for v in mine]))
        else:
            assert row["tile_log_likelihood"] == "" and row["decisions"] == "0"
    assert all(r["decisions"] == "0" for r in rows if r["context"] == "selfplay")
