import csv
import gzip
import inspect
from dataclasses import replace
from itertools import count
from pathlib import Path
from random import Random
from statistics import mean, pstdev

import numpy as np
import pytest

from lexio_rl import LexioEnv, Observation
from lexio_rl.agents import RandomAgent
from lexio_rl.evaluation import (
    DEFAULT_NUM_DEALS,
    TRAINING_SEED_LIMIT,
    agent_rng,
    evaluate,
    evaluation_deal,
    evaluation_seed,
)
from lexio_rl import evaluation


class FirstAgent:
    name = "First"

    def select_action(self, observation, legal_actions, rng):
        assert isinstance(observation, Observation)
        assert isinstance(rng, Random)
        assert isinstance(legal_actions, tuple)
        return legal_actions[0]


def read_results(folder: Path):
    with (folder / "eval.csv").open(encoding="utf-8", newline="") as source:
        summaries = list(csv.DictReader(source))
    with gzip.open(folder / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as source:
        deals = list(csv.DictReader(source))
    return summaries, deals


def without_time(rows):
    return [{key: value for key, value in row.items() if "time" not in key} for row in rows]


def test_fixed_deals_and_disjoint_seed_namespace() -> None:
    assert DEFAULT_NUM_DEALS == inspect.signature(evaluate).parameters["num_deals"].default == 3334
    seeds = []
    for players, tiles, size in [(3, 36, 12), (4, 52, 13), (5, 60, 12)]:
        for deal_id in (0, 1, 3333):
            hands = evaluation_deal(deal_id, players)
            assert hands == evaluation_deal(deal_id, players)
            assert all(len(hand) == size for hand in hands)
            assert sorted(tile for hand in hands for tile in hand) == list(range(tiles))
            seed = evaluation_seed(deal_id, players)
            assert seed >= TRAINING_SEED_LIMIT
            seeds.append(seed)
    assert len(set(seeds)) == len(seeds)
    assert evaluation_deal(0) != evaluation_deal(1)


def test_agent_streams_are_keyed_by_deal_rotation_seat_and_players() -> None:
    streams = []
    for deal in range(2):
        for rotation in range(3):
            for seat in range(3):
                stream = agent_rng(deal, rotation, seat)
                values = [stream.getrandbits(64) for _ in range(3)]
                other = agent_rng(deal, rotation, seat)
                assert values == [other.getrandbits(64) for _ in range(3)]
                streams.append(tuple(values))
    assert len(set(streams)) == len(streams)
    assert agent_rng(0, 0, 0, 3).getstate() != agent_rng(0, 0, 0, 4).getstate()


@pytest.mark.parametrize("players", [3, 4, 5])
def test_seat_rotation_preserves_hands_lead_and_deterministic_invariants(tmp_path, players) -> None:
    starts = []
    terminal_scores = []

    class RecordingAgent(FirstAgent):
        def __init__(self):
            self.first_turn = True

        def select_action(self, observation, legal_actions, rng):
            if self.first_turn:
                starts.append((self, observation.seat, tuple(np.flatnonzero(observation.hand))))
                self.first_turn = False
            return super().select_action(observation, legal_actions, rng)

    class RecordingEnv(LexioEnv):
        def reset(self, num_players, seed=None, *, hands=None):
            observation = super().reset(num_players, seed, hands=hands)
            if hands is not None:
                assert 8 in hands[observation.seat]  # cloud 3 starts every rotation
            return observation

        def step(self, action):
            result = super().step(action)
            if result.done:
                terminal_scores.append(result.scores)
            return result

    # Observe the existing environment's settled scores, not an alternative rule engine.
    original_env = evaluation.LexioEnv
    evaluation.LexioEnv = RecordingEnv
    try:
        metrics = evaluate(RecordingAgent, [RecordingAgent], tmp_path, num_players=players, num_deals=2)
    finally:
        evaluation.LexioEnv = original_env
    assert metrics[0].mean_score == 0
    assert metrics[0].win_rate == 1 / players
    _, rows = read_results(tmp_path)
    assert len(rows) == 2 * players
    assert len(starts) == 2 * players * players
    assert len({id(agent) for agent, _, _ in starts}) == len(starts)
    for row, scores in zip(rows, terminal_scores, strict=True):
        seat = int(row["seat"])
        assert int(row["score"]) == scores[seat]
        assert int(row["rank"]) == 1 + sum(score > scores[seat] for score in scores)
    for deal_id in range(2):
        subset = rows[deal_id * players : (deal_id + 1) * players]
        assert [int(row["seat"]) for row in subset] == list(range(players))
        assert {int(row["deal_id"]) for row in subset} == {deal_id}
        hands = evaluation_deal(deal_id, players)
        for _, seat, hand in starts[deal_id * players * players : (deal_id + 1) * players * players]:
            assert hand == hands[seat]


def test_random_reproducibility_prefix_and_matchup_order(tmp_path, monkeypatch) -> None:
    ticks = count(step=17)
    monkeypatch.setattr(evaluation, "perf_counter_ns", lambda: next(ticks))
    folders = [tmp_path / name for name in ("full", "repeat", "prefix", "alone")]
    evaluate(RandomAgent, [FirstAgent, RandomAgent], folders[0], num_deals=3)
    evaluate(RandomAgent, [FirstAgent, RandomAgent], folders[1], num_deals=3)
    # Fixed clock makes even gzip bytes comparable; filenames and mtime are absent.
    for name in ("eval.csv", "eval_deals.csv.gz"):
        assert (folders[0] / name).read_bytes() == (folders[1] / name).read_bytes()
    full_summary, full = read_results(folders[0])
    evaluate(RandomAgent, [FirstAgent, RandomAgent], folders[2], num_deals=1)
    _, prefix = read_results(folders[2])
    assert prefix == [row for row in full if int(row["deal_id"]) == 0]
    evaluate(RandomAgent, [RandomAgent], folders[3], num_deals=3)
    summary, alone = read_results(folders[3])
    assert alone == [row for row in full if row["opponent"] == "Random"]
    assert summary == [row for row in full_summary if row["opponent"] == "Random"]
    # Real wall-clock changes are the only excluded columns.
    monkeypatch.undo()
    evaluate(RandomAgent, [RandomAgent], folders[3], num_deals=3)
    actual_summary, actual = read_results(folders[3])
    assert without_time(actual) == without_time(alone)
    assert without_time(actual_summary) == without_time(summary)


def test_summary_recomputes_from_deals_and_times_only_evaluated_agent(tmp_path, monkeypatch) -> None:
    clock = 0

    class TimedAgent(FirstAgent):
        def select_action(self, observation, legal_actions, rng):
            nonlocal clock
            clock += 7
            return super().select_action(observation, legal_actions, rng)

    class SlowOpponent(FirstAgent):
        name = "Slow"

        def select_action(self, observation, legal_actions, rng):
            nonlocal clock
            clock += 100_000
            return super().select_action(observation, legal_actions, rng)

    monkeypatch.setattr(evaluation, "perf_counter_ns", lambda: clock)
    evaluate(TimedAgent, [SlowOpponent, RandomAgent], tmp_path, num_deals=3)
    summaries, rows = read_results(tmp_path)
    for summary in summaries:
        deals = [row for row in rows if row["opponent"] == summary["opponent"]]
        scores = [int(row["score"]) for row in deals]
        assert int(summary["rounds"]) == len(deals) == 9
        assert float(summary["mean_score"]) == mean(scores)
        assert float(summary["score_std"]) == pstdev(scores)
        assert float(summary["win_rate"]) == sum(int(row["rank"]) == 1 for row in deals) / len(deals)
        decisions = sum(int(row["decision_count"]) for row in deals)
        elapsed = sum(int(row["decision_time_ns"]) for row in deals)
        assert elapsed == 7 * decisions
        assert float(summary["decision_time_seconds"]) == elapsed / decisions / 1e9


def test_harness_uses_settled_scores_and_competition_ranks(tmp_path, monkeypatch) -> None:
    class SettlementFixture(LexioEnv):
        def step(self, action):
            result = super().step(action)
            if result.done:
                # Isolate the harness's score/rank contract from the rule engine.
                # D-58 settlement itself is covered by test_environment.py.
                return replace(result, scores=(12, 3, 3, -9, -9))
            return result

    monkeypatch.setattr(evaluation, "LexioEnv", SettlementFixture)
    evaluate(FirstAgent, [FirstAgent], tmp_path, num_players=5, num_deals=1)
    _, rows = read_results(tmp_path)
    assert [int(row["score"]) for row in rows] == [12, 3, 3, -9, -9]
    assert [int(row["rank"]) for row in rows] == [1, 2, 2, 4, 4]


@pytest.mark.parametrize("bad_seat", ["evaluated", "opponent"])
def test_illegal_actions_abort_without_writing_results(tmp_path, bad_seat) -> None:
    class BadAgent(FirstAgent):
        def select_action(self, observation, legal_actions, rng):
            return replace(legal_actions[0], tiles=(59,))

    evaluated, opponent = (BadAgent, FirstAgent) if bad_seat == "evaluated" else (FirstAgent, BadAgent)
    with pytest.raises(ValueError, match="illegal action.*deal=0"):
        evaluate(evaluated, [opponent], tmp_path, num_deals=1)
    assert list(tmp_path.iterdir()) == []


def test_rejects_shared_instances_and_duplicate_opponent_names(tmp_path) -> None:
    singleton = FirstAgent()
    with pytest.raises(ValueError, match="independent"):
        evaluate(lambda: singleton, [lambda: singleton], tmp_path, num_deals=1)
    with pytest.raises(ValueError, match="Duplicate opponent"):
        evaluate(FirstAgent, [RandomAgent, RandomAgent], tmp_path, num_deals=1)


@pytest.mark.parametrize("kwargs", [{"num_players": 2}, {"num_deals": 0}, {"num_deals": -1}, {"num_deals": 1.5}])
def test_invalid_evaluation_arguments(tmp_path, kwargs) -> None:
    with pytest.raises(ValueError):
        evaluate(FirstAgent, [FirstAgent], tmp_path, **kwargs)


def test_invalid_deal_and_rng_arguments() -> None:
    with pytest.raises(ValueError):
        evaluation_deal(-1)
    with pytest.raises(ValueError):
        agent_rng(0, 3, 0)
    with pytest.raises(ValueError):
        agent_rng(0, 0, -1)
