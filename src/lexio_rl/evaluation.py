"""Fixed evaluation deals, seat rotation, and reproducible CSV results (D-63)."""

import csv
import gzip
import io
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from operator import index
from pathlib import Path
from random import Random
from statistics import mean, pstdev
from time import perf_counter_ns

from .agents import Agent
from .environment import Action, LexioEnv, Observation, PublicHistory

DEFAULT_NUM_DEALS = 3_334
TRAINING_SEED_LIMIT = 1 << 64
EVALUATION_SEED_BASE = 1 << 256
AgentFactory = Callable[[], Agent]


@dataclass(frozen=True, eq=False)
class DecisionRecord:
    """One evaluated-agent decision as a decision observer sees it (Spec 5-1).

    ``true_hands`` are the actual hands in seat order. Observers may read them to
    compute metrics (phase cells, Oracle agreement, belief accuracy); agents never
    see this record.
    """

    deal_id: int
    seat: int
    agent: str
    opponent: str
    observation: Observation
    public_history: PublicHistory
    true_hands: tuple[tuple[int, ...], ...]
    legal_actions: tuple[Action, ...]
    action: Action


DecisionObserver = Callable[[DecisionRecord], None]


def _context_keys(agent: Agent) -> tuple[bool, bool]:
    """Which extra decision inputs an agent declared: (public history, true hands).

    Agents opt in with ``wants_public_history = True`` (public information only, D-04)
    or ``privileged = True`` (actual hands; Oracle only). Undeclared agents are called
    exactly as before with ``select_action(observation, legal_actions, rng)`` (D-63).
    """
    return getattr(agent, "wants_public_history", False) is True, getattr(agent, "privileged", False) is True


def _decision_context(env: LexioEnv, wants_history: bool, privileged: bool) -> dict[str, object]:
    context: dict[str, object] = {}
    if wants_history:
        context["public_history"] = env.public_history()
    if privileged:
        context["true_hands"] = env.true_hands()
    return context


def _nonnegative(value: int, name: str) -> int:
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _players(num_players: int) -> int:
    num_players = _nonnegative(num_players, "num_players")
    if num_players not in (3, 4, 5):
        raise ValueError("num_players must be 3, 4, or 5")
    return num_players


def evaluation_seed(deal_id: int, num_players: int = 3) -> int:
    """Injectively map player count and ID above the reserved training seed range."""
    return EVALUATION_SEED_BASE + 3 * _nonnegative(deal_id, "deal_id") + _players(num_players) - 3


def evaluation_deal(deal_id: int, num_players: int = 3) -> tuple[tuple[int, ...], ...]:
    """Return the fixed initial hands in seat order; cloud 3 determines the lead."""
    env = LexioEnv()
    env.reset(num_players, seed=evaluation_seed(deal_id, num_players))
    return env.true_hands()


def agent_rng(deal_id: int, rotation: int, seat: int, num_players: int = 3) -> Random:
    """An independent stream per round/seat, independent of policy name or match order."""
    num_players = _players(num_players)
    deal_id = _nonnegative(deal_id, "deal_id")
    rotation = _nonnegative(rotation, "rotation")
    seat = _nonnegative(seat, "seat")
    if rotation >= num_players or seat >= num_players:
        raise ValueError("rotation and seat must be less than num_players")
    key = f"lexio-rl/evaluation/v1/agent/{num_players}/{deal_id}/{rotation}/{seat}"
    seed = EVALUATION_SEED_BASE + int.from_bytes(sha256(key.encode("ascii")).digest(), "big")
    return Random(seed)


@dataclass(frozen=True)
class ExperimentalSchedule:
    """Explicit opt-in schedules; the official deals and RNG remain unchanged.

    IDs are unsigned 64-bit. Development and confirmation seed ranges start
    at 2**512 and 2**768, above official seeds for all unsigned-64-bit IDs.
    """

    name: str

    def __post_init__(self) -> None:
        if self.name not in ("development-v1", "confirmation-v1"):
            raise ValueError("Unknown experimental schedule")

    @property
    def seed_base(self) -> int:
        return 1 << (512 if self.name == "development-v1" else 768)

    def seed(self, deal_id: int, num_players: int = 3) -> int:
        deal_id = _nonnegative(deal_id, "deal_id")
        if deal_id >= 1 << 64:
            raise ValueError("Experimental deal IDs must be less than 2**64")
        return self.seed_base + 3 * deal_id + _players(num_players) - 3

    def deal(self, deal_id: int, num_players: int = 3) -> tuple[tuple[int, ...], ...]:
        env = LexioEnv()
        env.reset(num_players, seed=self.seed(deal_id, num_players))
        return env.true_hands()

    def rng(self, deal_id: int, rotation: int, seat: int, num_players: int = 3) -> Random:
        self.seed(deal_id, num_players)
        rotation, seat = _nonnegative(rotation, "rotation"), _nonnegative(seat, "seat")
        if rotation >= num_players or seat >= num_players:
            raise ValueError("rotation and seat must be less than num_players")
        key = f"lexio-rl/experiment/{self.name}/agent/{num_players}/{deal_id}/{rotation}/{seat}"
        return Random(self.seed_base + int.from_bytes(sha256(key.encode("ascii")).digest(), "big"))


DEVELOPMENT_SCHEDULE = ExperimentalSchedule("development-v1")
CONFIRMATION_SCHEDULE = ExperimentalSchedule("confirmation-v1")


@dataclass(frozen=True)
class DealResult:
    deal_id: int
    seat: int
    agent: str
    opponent: str
    score: int
    rank: int
    decision_count: int
    decision_time_ns: int


@dataclass(frozen=True)
class EvaluationMetrics:
    agent: str
    opponent: str
    rounds: int
    mean_score: float
    score_std: float
    win_rate: float
    decision_time_seconds: float


def summarize_deals(rows: Sequence[DealResult]) -> EvaluationMetrics:
    """Aggregate one matchup, using population score SD and action-weighted time."""
    if not rows:
        raise ValueError("Cannot summarize an empty evaluation")
    matchup = (rows[0].agent, rows[0].opponent)
    if any((row.agent, row.opponent) != matchup for row in rows):
        raise ValueError("Expected a single agent/opponent matchup")
    decisions = sum(row.decision_count for row in rows)
    if decisions <= 0:
        raise ValueError("Expected at least one evaluated-agent decision")
    scores = [row.score for row in rows]
    return EvaluationMetrics(
        *matchup, len(rows), mean(scores), pstdev(scores),
        sum(row.rank == 1 for row in rows) / len(rows),
        sum(row.decision_time_ns for row in rows) / decisions / 1_000_000_000,
    )


def _name(agent: Agent) -> str:
    if not isinstance(agent.name, str) or not agent.name.strip():
        raise ValueError("Agents must have a nonempty name")
    return agent.name


def _matchup(
    agent_factory: AgentFactory, opponent_factory: AgentFactory, num_players: int, num_deals: int,
    schedule: ExperimentalSchedule | None = None,
    observer: DecisionObserver | None = None,
) -> list[DealResult]:
    rows = []
    names = None
    for deal_id in range(num_deals):
        hands = evaluation_deal(deal_id, num_players) if schedule is None else schedule.deal(deal_id, num_players)
        for rotation in range(num_players):
            # Fresh instances prevent policy state leaking between rounds or seats.
            agents = [
                agent_factory() if seat == rotation else opponent_factory()
                for seat in range(num_players)
            ]
            if len({id(agent) for agent in agents}) != num_players:
                raise ValueError("Agent factories must return independent instances per seat")
            agent_name = _name(agents[rotation])
            opponent_name = _name(agents[(rotation + 1) % num_players])
            if any(_name(agent) != opponent_name for seat, agent in enumerate(agents) if seat != rotation):
                raise ValueError("All opponent seats must have the same name")
            if names is not None and names != (agent_name, opponent_name):
                raise ValueError("Agent factory names must be stable across rounds")
            names = (agent_name, opponent_name)
            make_rng = agent_rng if schedule is None else schedule.rng
            streams = [make_rng(deal_id, rotation, seat, num_players) for seat in range(num_players)]
            access = [_context_keys(agent) for agent in agents]
            env = LexioEnv()
            observation = env.reset(num_players, hands=hands)
            decision_count = decision_time_ns = 0
            while True:
                seat = observation.seat
                legal_actions = env.legal_actions()
                # Built before the clock starts: harness bookkeeping is not decision time.
                context = _decision_context(env, *access[seat])
                if seat == rotation:
                    start = perf_counter_ns()
                    action = agents[seat].select_action(observation, legal_actions, streams[seat], **context)
                    decision_time_ns += perf_counter_ns() - start
                    decision_count += 1
                else:
                    action = agents[seat].select_action(observation, legal_actions, streams[seat], **context)
                if not isinstance(action, Action) or action not in legal_actions:
                    raise ValueError(
                        f"Agent {_name(agents[seat])!r} returned an illegal action "
                        f"(deal={deal_id}, rotation={rotation}, seat={seat})"
                    )
                if observer is not None and seat == rotation:
                    observer(DecisionRecord(
                        deal_id, rotation, agent_name, opponent_name, observation,
                        env.public_history(), env.true_hands(), legal_actions, action,
                    ))
                result = env.step(action)
                if result.done:
                    assert result.scores is not None
                    score = result.scores[rotation]
                    rank = 1 + sum(other > score for other in result.scores)
                    rows.append(DealResult(
                        deal_id, rotation, agent_name, opponent_name, score, rank,
                        decision_count, decision_time_ns,
                    ))
                    break
                assert result.observation is not None
                observation = result.observation
    return rows


def _csv_bytes(rows: Sequence[DealResult] | Sequence[EvaluationMetrics]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(asdict(rows[0])), lineterminator="\n")
    writer.writeheader()
    writer.writerows(asdict(row) for row in rows)
    return output.getvalue().encode("utf-8")


def evaluate(
    agent_factory: AgentFactory,
    opponent_factories: Sequence[AgentFactory],
    output_dir: str | Path,
    *,
    num_players: int = 3,
    num_deals: int = DEFAULT_NUM_DEALS,
    schedule: ExperimentalSchedule | None = None,
    observer: DecisionObserver | None = None,
) -> tuple[EvaluationMetrics, ...]:
    """Evaluate the prefix of fixed deals against each opponent in supplied order.

    Factories create a fresh policy for every seat in every round. Policies must
    use only the supplied RNG for randomness. Cross-play uses two calls with
    the factories exchanged, writing each seat composition to its own folder.

    ``observer`` is called after every evaluated-agent decision with a
    ``DecisionRecord`` (Spec 5-1). It receives no agent RNG and cannot change
    the round, so results are identical with or without it.
    """
    num_players = _players(num_players)
    num_deals = _nonnegative(num_deals, "num_deals")
    if not num_deals or not opponent_factories:
        raise ValueError("Specify at least one deal and one opponent factory")
    rows: list[DealResult] = []
    metrics = []
    opponent_names: set[str] = set()
    for opponent_factory in opponent_factories:
        matchup = _matchup(agent_factory, opponent_factory, num_players, num_deals, schedule, observer)
        summary = summarize_deals(matchup)
        if summary.opponent in opponent_names:
            raise ValueError(f"Duplicate opponent name: {summary.opponent!r}")
        opponent_names.add(summary.opponent)
        if metrics and summary.agent != metrics[0].agent:
            raise ValueError("Evaluated agent name must be stable across matchups")
        rows.extend(matchup)
        metrics.append(summary)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval.csv").write_bytes(_csv_bytes(metrics))
    with (output_dir / "eval_deals.csv.gz").open("wb") as raw:
        # Omit path and wall-clock metadata from the gzip header.
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            compressed.write(_csv_bytes(rows))
    return tuple(metrics)
