"""Spec 5-1 (#41): public history, privileged true hands and decision observers in the harness.

The extension must not change anything for agents that do not ask for it: the golden
hashes below were produced by the harness *before* the extension (fixed clock, D-63).
"""
import hashlib
from pathlib import Path

import pytest

from lexio_rl import LexioEnv, PublicHistory
from lexio_rl import evaluation
from lexio_rl.agents import GreedyAgent, RandomAgent, SmartAgent
from lexio_rl.evaluation import DecisionRecord, evaluate, evaluation_deal

GOLDEN = {
    "RandomAgent": ("274af0c2923b5d75776f30340097c3a3b06d5d7923aa3af432b9321a3e6836d2",
                    "6a991082d4e768a37d925964ad6d5a64d3309b9d48b5dda4c9a4f9edf12f3a85"),
    "GreedyAgent": ("56752eecaa0f47c57d8db5bb90d7eb2419bdaf57f79d1962c45c3643881c0e45",
                    "9d6519dfb39f3b1ab1ba88dd23ad5b0741923f71387f5868f5e9fe1ceda0aed5"),
    "SmartAgent": ("60dfdc5478eeb147596ffd7349ddd04d192cae7118a1f2535b743e9b13f6adb6",
                   "4bbb842e5f9d1382fa28fa97c00e764d21a6c42a3ba989ab66a55519084ed0db"),
    "MCQ": ("1045c39ec0735eaebc0b214a6290efd4fcdc700a491a5b9d34f344ef45750e89",
            "0b2b2a213c43371abbf2a9002213a9c8735220bce81d9a6f7fdf3645ea55f000"),
    # torch.manual_seed(1) / (2), dim 32: produced by the main branch before Spec 5.
    "SARSA": ("903575cb52f18f97f399f87a75c729ac4b092054c732ed43a97ad139824c9497",
              "0e1a6286c9896e5ff5780304cdd058627f00172226ae24fc111304197e85ba70"),
    "Q-learning": ("ce52acbd5a5f9a9d2176a65768a5d1b16d27388c7ad48bcd99e0a1177ed14d3e",
                   "e176bfd893986ce203ff84fe204e3c9cfc452893577fc3dbfc637536101c7215"),
}
OPPONENTS = [RandomAgent, GreedyAgent, SmartAgent]


def hashes(folder: Path) -> tuple[str, str]:
    return tuple(hashlib.sha256((folder / name).read_bytes()).hexdigest()
                 for name in ("eval.csv", "eval_deals.csv.gz"))


@pytest.fixture
def fixed_clock(monkeypatch):
    monkeypatch.setattr(evaluation, "perf_counter_ns", lambda: 0)


class CountingObserver:
    def __init__(self):
        self.records: list[DecisionRecord] = []

    def __call__(self, record: DecisionRecord) -> None:
        self.records.append(record)


@pytest.mark.parametrize("agent", OPPONENTS, ids=lambda a: a.__name__)
def test_rule_agents_match_pre_extension_bytes_with_and_without_observer(tmp_path, fixed_clock, agent):
    evaluate(agent, OPPONENTS, tmp_path / "plain", num_deals=4)
    assert hashes(tmp_path / "plain") == GOLDEN[agent.__name__]
    evaluate(agent, OPPONENTS, tmp_path / "observed", num_deals=4, observer=CountingObserver())
    assert hashes(tmp_path / "observed") == GOLDEN[agent.__name__]


def test_stage1_policy_matches_pre_extension_bytes(tmp_path, fixed_clock):
    torch = pytest.importorskip("torch")
    from lexio_rl.training.mc_q import MonteCarloQAgent
    from lexio_rl.training.network import LexioActionScorer

    torch.manual_seed(0)
    model = LexioActionScorer(dim=32, heads=4)
    evaluate(lambda: MonteCarloQAgent(model), OPPONENTS, tmp_path, num_deals=4,
             observer=CountingObserver())
    assert hashes(tmp_path) == GOLDEN["MCQ"]


@pytest.mark.parametrize("name,module,agent,seed", [
    ("SARSA", "sarsa", "SarsaAgent", 1), ("Q-learning", "q_learning", "QLearningAgent", 2),
])
def test_td_policies_match_pre_extension_bytes(tmp_path, fixed_clock, name, module, agent, seed):
    torch = pytest.importorskip("torch")
    import importlib
    from lexio_rl.training.network import LexioActionScorer

    cls = getattr(importlib.import_module(f"lexio_rl.training.{module}"), agent)
    torch.manual_seed(seed)
    model = LexioActionScorer(dim=32, heads=4)
    evaluate(lambda: cls(model), OPPONENTS, tmp_path, num_deals=4, observer=CountingObserver())
    assert hashes(tmp_path) == GOLDEN[name]


class Recorder:
    """Plays the first legal action and records exactly what the harness passed."""

    calls: list[tuple[str, dict]] = []

    def __init__(self, name="Rec"):
        self.name = name

    def select_action(self, observation, legal_actions, rng, **context):
        type(self).calls.append((self.name, context))
        return legal_actions[0]


class Plain(Recorder):
    calls = []


class PublicOnly(Recorder):
    calls = []
    wants_public_history = True


class Privileged(Recorder):
    calls = []
    privileged = True


class Both(Recorder):
    calls = []
    wants_public_history = True
    privileged = True


def test_context_is_passed_only_to_agents_that_declare_it(tmp_path):
    for cls in (Plain, PublicOnly, Privileged, Both):
        cls.calls.clear()
    # Every agent class sits both as evaluated agent and as opponent of another class.
    evaluate(lambda: Plain("P"), [lambda: Both("B")], tmp_path / "a", num_deals=2)
    evaluate(lambda: PublicOnly("U"), [lambda: Privileged("V")], tmp_path / "b", num_deals=2)
    assert Plain.calls and all(context == {} for _, context in Plain.calls)
    assert PublicOnly.calls and all(set(context) == {"public_history"} for _, context in PublicOnly.calls)
    assert Privileged.calls and all(set(context) == {"true_hands"} for _, context in Privileged.calls)
    assert Both.calls and all(set(context) == {"public_history", "true_hands"} for _, context in Both.calls)


class Checker:
    """Checks that every passed history and hand set is the actual one."""

    name = "Checker"
    wants_public_history = True
    privileged = True

    def __init__(self):
        self.env = None

    def select_action(self, observation, legal_actions, rng, *, public_history, true_hands):
        assert isinstance(public_history, PublicHistory)
        replayed = LexioEnv.from_sample(public_history, true_hands)
        assert replayed.current_player == observation.seat
        assert replayed.legal_actions() == legal_actions
        assert (replayed.observe().hand == observation.hand).all()
        assert isinstance(true_hands, tuple) and all(isinstance(hand, tuple) for hand in true_hands)
        return legal_actions[-1]


def test_public_history_and_true_hands_are_the_actual_round_state(tmp_path):
    evaluate(Checker, [RandomAgent], tmp_path, num_deals=2)


def test_observer_sees_every_evaluated_decision_with_full_context(tmp_path, fixed_clock):
    observer = CountingObserver()
    evaluate(RandomAgent, [GreedyAgent, RandomAgent], tmp_path, num_deals=2, observer=observer)
    import csv
    import gzip
    with gzip.open(tmp_path / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(observer.records) == sum(int(row["decision_count"]) for row in rows)
    first = observer.records[0]
    assert (first.deal_id, first.seat, first.agent, first.opponent) == (0, 0, "Random", "Greedy")
    assert first.true_hands == evaluation_deal(0)
    assert first.public_history.moves == ()
    for record in observer.records:
        assert record.observation.seat == record.seat
        assert record.action in record.legal_actions
        assert len(record.true_hands) == 3
        replayed = LexioEnv.from_sample(record.public_history, record.true_hands)
        assert replayed.legal_actions() == record.legal_actions
    per_round = {}
    for record in observer.records:
        key = (record.opponent, record.deal_id, record.seat)
        per_round[key] = per_round.get(key, 0) + 1
    assert per_round == {
        (row["opponent"], int(row["deal_id"]), int(row["seat"])): int(row["decision_count"]) for row in rows
    }


def test_observer_does_not_touch_agent_streams(tmp_path, fixed_clock):
    class Greedy(CountingObserver):
        def __call__(self, record):
            super().__call__(record)
            # An observer has no agent RNG; consuming the global RNG must not matter either.
            import random
            random.random()

    evaluate(RandomAgent, OPPONENTS, tmp_path, num_deals=4, observer=Greedy())
    assert hashes(tmp_path) == GOLDEN["RandomAgent"]


def test_runner_adapter_passes_observer_and_privileged_agents(tmp_path):
    from lexio_rl.experiments.evaluation_adapter import HarnessEvaluator

    Privileged.calls.clear()
    observer = CountingObserver()
    summaries = HarnessEvaluator().evaluate(
        lambda: Privileged("Oracle-like"), ["Random", "Smart"], tmp_path,
        num_players=3, num_deals=1, observer=observer,
    )
    assert [s.opponent for s in summaries] == ["Random", "Smart"]
    assert {record.opponent for record in observer.records} == {"Random", "Smart"}
    assert Privileged.calls and all(set(context) == {"true_hands"} for _, context in Privileged.calls)
