"""Fixed phase cells and ``phase.csv`` (docs/spec/05-experiments.md 분석 2, D-50, Spec 5-3 #43).

Cells are fixed before any stage-2 result exists (D-100): the smallest opponent hand
(1 / 2-3 / 4-6 / 7+) x situation (lead / floor of 1, 2, 3 or 5 tiles) x whether my
hand holds a 1 or a 2. Every decision falls in exactly one of the 40 cells.
``PhaseObserver`` is a harness decision observer (D-97); it only reads records.
"""

import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .belief import ONE_TILES, TWO_TILES, opponent_count
from .environment import Action, ActionKind, Observation
from .evaluation import DecisionRecord

MIN_TILE_BUCKETS = ("1", "2-3", "4-6", "7+")
SITUATIONS = ("lead", "floor1", "floor2", "floor3", "floor5")
ONE_OR_TWO = ("yes", "no")
PHASE_CELLS = tuple(
    (bucket, situation, one_two)
    for bucket in MIN_TILE_BUCKETS for situation in SITUATIONS for one_two in ONE_OR_TWO
)
PHASE_COLUMNS = (
    "agent", "opponent", "min_opponent_tiles", "situation", "has_one_or_two",
    "decisions", "pass_rate", "one_two_rate", "one_two_legal_decisions", "one_two_when_legal_rate",
    "oracle_agreement",
)
ONE_TWO_TILES = frozenset((*ONE_TILES, *TWO_TILES))

PhaseCell = tuple[str, str, str]
# The Oracle reference action for a decision (S2-Oracle seed 1's argmax, D-101).
ReferencePolicy = Callable[[DecisionRecord], Action]


def min_tile_bucket(tiles: int) -> str:
    if tiles < 1:
        raise ValueError("An opponent in an active round holds at least one tile")
    if tiles == 1:
        return "1"
    if tiles <= 3:
        return "2-3"
    if tiles <= 6:
        return "4-6"
    return "7+"


def phase_cell(observation: Observation) -> PhaseCell:
    counts = observation.opponent_remaining_counts[: opponent_count(observation)]
    bucket = min_tile_bucket(int(counts.min()))
    situation = "lead" if observation.is_leading else f"floor{int(observation.floor_tiles.sum())}"
    if situation not in SITUATIONS:
        raise ValueError(f"Unexpected floor size in {situation}")
    has_one_two = bool(np.asarray(observation.hand)[sorted(ONE_TWO_TILES)].any())
    return bucket, situation, "yes" if has_one_two else "no"


def plays_one_or_two(action: Action) -> bool:
    return any(tile in ONE_TWO_TILES for tile in action.tiles)


class PhaseObserver:
    """Counts evaluated-agent decisions per opponent and cell; writes ``phase.csv``.

    Rates are over the cell's decisions: pass rate (blank for lead cells, where
    passing is illegal), the rate of plays containing a 1 or a 2, and agreement
    with ``reference`` (blank without a reference). ``one_two_when_legal_rate`` is
    the rate of 1/2 plays among the decisions where some legal combination held a
    1 or a 2 (``one_two_legal_decisions``, D-103). Cells without decisions keep
    their row with zero decisions and blank rates.
    """

    def __init__(self, reference: ReferencePolicy | None) -> None:
        self.reference = reference
        self.agent: str | None = None
        self.opponents: list[str] = []
        self.counts: dict[tuple[str, PhaseCell], list[int]] = {}

    def __call__(self, record: DecisionRecord) -> None:
        if self.agent is None:
            self.agent = record.agent
        elif record.agent != self.agent:
            raise ValueError("One phase observer per evaluated agent")
        if record.opponent not in self.opponents:
            self.opponents.append(record.opponent)
        counts = self.counts.setdefault((record.opponent, phase_cell(record.observation)), [0, 0, 0, 0, 0])
        counts[0] += 1
        counts[1] += record.action.kind == ActionKind.PASS
        counts[2] += plays_one_or_two(record.action)
        if self.reference is not None:
            counts[3] += record.action == self.reference(record)
        # Playing a 1 or 2 implies one was legal, so counts[2] is also the numerator of this rate.
        counts[4] += any(plays_one_or_two(action) for action in record.legal_actions)

    def rows(self) -> list[dict[str, str]]:
        rows = []
        for opponent in self.opponents:
            for cell in PHASE_CELLS:
                decisions, passes, one_two, agree, legal = self.counts.get((opponent, cell), [0, 0, 0, 0, 0])

                def rate(count: int, total: int = decisions) -> str:
                    return repr(count / total) if total else ""

                rows.append({
                    "agent": self.agent or "", "opponent": opponent,
                    "min_opponent_tiles": cell[0], "situation": cell[1], "has_one_or_two": cell[2],
                    "decisions": str(decisions),
                    "pass_rate": "" if cell[1] == "lead" else rate(passes),
                    "one_two_rate": rate(one_two),
                    "one_two_legal_decisions": str(legal),
                    "one_two_when_legal_rate": rate(one_two, legal),
                    "oracle_agreement": rate(agree) if self.reference is not None else "",
                })
        return rows

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=PHASE_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows())
