"""Belief accuracy by context, source and phase cell: ``belief.csv`` (Spec 5-4 #44, D-37, D-102).

Contexts: ``selfplay`` (the evaluated policy in every seat on the first evaluation
deals) and ``smart`` (the evaluated agent's decisions in the final evaluation
against Smart). Sources are named owner-probability functions, e.g. the B1
baseline n_j / |U| and the B2 classifier. Rows: context x source x (all + 40 cells).
``probe.csv`` (B0 probing, Spec 5-5) uses the same columns.
"""

import csv
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .belief import belief_accuracy
from .environment import Observation, PublicHistory
from .phase import PHASE_CELLS, phase_cell

CONTEXTS = ("selfplay", "smart")
ALL = ("all", "all", "all")
BELIEF_COLUMNS = (
    "agent", "context", "source", "min_opponent_tiles", "situation", "has_one_or_two",
    "decisions", "tile_log_likelihood", "count_error",
)
# Owner probabilities (60 x 4, tile-major) from my observation and the public history only.
BeliefSource = Callable[[Observation, PublicHistory], NDArray[np.floating]]


class BeliefAccuracy:
    def __init__(self, sources: Mapping[str, BeliefSource]) -> None:
        if not sources:
            raise ValueError("At least one belief source")
        self.sources = dict(sources)
        self.agent: str | None = None
        self.totals: dict[tuple[str, str, tuple[str, str, str]], list[float]] = {}

    def add(self, context: str, agent: str, observation: Observation, history: PublicHistory,
            true_hands: Sequence[Sequence[int]]) -> None:
        if context not in CONTEXTS:
            raise ValueError(f"Unknown context {context!r}")
        if self.agent is None:
            self.agent = agent
        elif agent != self.agent:
            raise ValueError("One belief-accuracy table per evaluated agent")
        cell = phase_cell(observation)
        for name, source in self.sources.items():
            log_likelihood, error = belief_accuracy(source(observation, history), observation, true_hands)
            for key in ((context, name, ALL), (context, name, cell)):
                total = self.totals.setdefault(key, [0, 0.0, 0.0])
                total[0] += 1
                total[1] += log_likelihood
                total[2] += error

    def rows(self) -> list[dict[str, str]]:
        rows = []
        for context in CONTEXTS:
            for name in self.sources:
                for cell in (ALL, *PHASE_CELLS):
                    decisions, log_likelihood, error = self.totals.get((context, name, cell), [0, 0.0, 0.0])
                    rows.append({
                        "agent": self.agent or "", "context": context, "source": name,
                        "min_opponent_tiles": cell[0], "situation": cell[1], "has_one_or_two": cell[2],
                        "decisions": str(decisions),
                        "tile_log_likelihood": repr(log_likelihood / decisions) if decisions else "",
                        "count_error": repr(error / decisions) if decisions else "",
                    })
        return rows

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=BELIEF_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows())
