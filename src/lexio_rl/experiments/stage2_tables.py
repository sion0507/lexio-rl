"""2단계 합치기 표 (스펙 5-6 #46, 05-experiments.md 분석 2, D-46, D-105).

`aggregate`가 읽은 정식 결과 중 2단계 실행(실험 이름이 `S2-`로 시작하고 belief 수준이 B0·B1·B2·Oracle)만
골라 아래 표를 만든다. 2단계 실행이 하나도 없으면 아무 파일도 쓰지 않는다 (1단계 합치기 결과는 그대로).
SMOKE처럼 다른 실험 이름의 2단계 설정 결과는 2단계 표에 넣지도, 파일 검사로 건너뛰지도 않는다.

| 파일 | 내용 |
| --- | --- |
| stage2_ablation.csv | belief 수준별 주 지표(Smart 상대 평균 점수) 시드 평균·95% t 구간(D-67), 승률, Random·Greedy 보조 점수 |
| stage2_recovery.csv | 숨은 정보 가치 Δ = 주 지표(Oracle) − 주 지표(B0)와 Welch 95% 구간, 회수율 R_k와 분자의 구간 |
| stage2_deal_distribution.csv | 평가 분배마다 (좌석 회전·시드 평균) Oracle − B0 점수 차이의 분위수와 높음·같음·낮음 비율 |
| stage2_belief_accuracy.csv | 출처(B0 probe·B1 기준선·B2 분류 모델) × 자기대국·Smart 정확도와 그 차이 |
| stage2_phase.csv | belief 수준 × 상대 × 국면 칸(차원별 합계와 전체 포함)의 결정 수 가중 비율, Smart 칸별 belief 정확도(로그우도·장수 오차) |
| stage2_h4.csv | H4: Oracle 일치율의 "상대 최소 남은 장수 3장 이하" 국면 대 나머지 |

수준은 meta.json의 설정으로 정한다: `trainer = "b0_probe"`면 B0, 그 밖에는 `belief_level`(b1·b2·oracle).
"""

import csv
import gzip
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

from ..belief_metrics import BELIEF_COLUMNS as BELIEF_FILE_COLUMNS
from ..phase import PHASE_COLUMNS as PHASE_FILE_COLUMNS
from ..stage2_names import (
    BELIEF_FILE, LEVEL_B0, LEVEL_LABELS, LEVELS, ORACLE, OWN_SOURCE, PHASE_FILE, PROBE_FILE, RESULT_FILES,
)
from ..stage2_names import level_of as _config_level
from .aggregate import AggregateError, RunResult, _fmt, _write_csv, confidence_interval, t_critical

STAGE2_EXPERIMENT_PREFIX = "S2-"   # 05-experiments.md의 2단계 실험 이름 (S2-B0, S2-Oracle ...)
ORACLE_LEVEL = LEVEL_LABELS[ORACLE]
MAIN_OPPONENT = "Smart"
SIDE_OPPONENTS = ("Random", "Greedy")
CELL_FIELDS = ("min_opponent_tiles", "situation", "has_one_or_two")
LOW_TILES = ("1", "2-3")          # H4: 상대 최소 남은 장수 3장 이하
SMALL_DELTA_NOTE = "숨은 정보 가치가 작음 (Δ 구간이 0을 포함)"
NO_DELTA_INTERVAL_NOTE = "Δ 구간 없음 (시드 1개)"


def level_of(meta: dict) -> str | None:
    """2단계 표에 넣을 belief 수준. 실험 이름이 `S2-`로 시작하지 않거나 1단계 설정이면 None."""
    if not str(meta.get("experiment", "")).startswith(STAGE2_EXPERIMENT_PREFIX):
        return None
    config = meta.get("config", {})
    return _config_level(config.get("trainer"), config.get("trainer_options"))


FILE_COLUMNS = {PHASE_FILE: PHASE_FILE_COLUMNS, BELIEF_FILE: BELIEF_FILE_COLUMNS, PROBE_FILE: BELIEF_FILE_COLUMNS}


def missing_stage2_files(result: RunResult) -> list[str]:
    """그 수준이 써야 하는 파일 중 없거나 열이 모자란 파일 (합치기가 이유와 함께 건너뜀)."""
    level = level_of(result.meta)
    if level is None:
        return []
    problems = []
    for name in RESULT_FILES[level]:
        path = result.directory / name
        if not path.is_file():
            problems.append(name)
            continue
        with path.open(encoding="utf-8", newline="") as file:
            header = next(csv.reader(file), [])
        absent = [column for column in FILE_COLUMNS[name] if column not in header]
        if absent:
            problems.append(f"{name}의 열 {', '.join(absent)}")
    return problems


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _eval_score(result: RunResult, opponent: str, column: str = "mean_score") -> float | None:
    row = next((row for row in result.eval_rows if row["opponent"] == opponent), None)
    return None if row is None else float(row[column])


# ---------------------------------------------------------------- 차이 구간 (D-105)


@dataclass(frozen=True)
class Difference:
    estimate: float
    half_width: float | None
    df: float | None

    @property
    def low(self) -> float | None:
        return None if self.half_width is None else self.estimate - self.half_width

    @property
    def high(self) -> float | None:
        return None if self.half_width is None else self.estimate + self.half_width

    def contains_zero(self) -> bool | None:
        return None if self.half_width is None else self.low <= 0 <= self.high


def welch_difference(a: Sequence[float], b: Sequence[float]) -> Difference:
    """mean(a) − mean(b)와 Welch t 95% 구간. 자유도가 소수면 내림한 정수의 t값을 씀(보수적, D-105).
    어느 그룹이든 시드가 1개면 구간 없음."""
    estimate = mean(a) - mean(b)
    if len(a) < 2 or len(b) < 2:
        return Difference(estimate, None, None)
    va, vb = stdev(a) ** 2 / len(a), stdev(b) ** 2 / len(b)
    se2 = va + vb
    if se2 == 0:
        return Difference(estimate, 0.0, math.inf)
    df = se2 ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return Difference(estimate, t_critical(max(1, math.floor(df))) * math.sqrt(se2), df)


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """선형 보간 분위수 (numpy 기본값과 같은 정의)."""
    position = (len(sorted_values) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


# ---------------------------------------------------------------- 표


ABLATION_COLUMNS = (
    "level", "config", "n_seeds", "seeds", "main_score", "main_seed_std", "main_ci95_low", "main_ci95_high",
    "main_ci95_half_width", "win_rate", "random_score", "greedy_score",
)
RECOVERY_COLUMNS = ("quantity", "estimate", "difference", "difference_ci95_low", "difference_ci95_high",
                    "welch_df", "note")
DEAL_COLUMNS = ("n_deals", "mean", "min", "p05", "p25", "p50", "p75", "p95", "max",
                "oracle_higher", "equal", "oracle_lower")
BELIEF_COLUMNS = (
    "level", "source", "n_seeds",
    "selfplay_tile_log_likelihood", "smart_tile_log_likelihood", "smart_minus_selfplay_tile_log_likelihood",
    "selfplay_count_error", "smart_count_error", "smart_minus_selfplay_count_error",
)
PHASE_COLUMNS = (
    "level", "opponent", *CELL_FIELDS, "n_seeds", "decisions", "pass_rate", "one_two_rate",
    "one_two_legal_decisions", "one_two_when_legal_rate", "oracle_agreement", "smart_tile_log_likelihood",
    "smart_count_error",
)
H4_COLUMNS = ("level", "opponent", "low_decisions", "low_oracle_agreement", "rest_decisions",
              "rest_oracle_agreement", "low_minus_rest")


def _by_level(results: Iterable[RunResult]) -> dict[str, list[RunResult]]:
    groups: dict[str, list[RunResult]] = defaultdict(list)
    for result in results:
        level = level_of(result.meta)
        if level is not None:
            groups[level].append(result)
    for level, runs in groups.items():
        configs = sorted({run.meta["config_name"] for run in runs})
        if len(configs) > 1:
            raise AggregateError(
                f"2단계 {level} 수준의 설정이 여러 개입니다 ({', '.join(configs)}). "
                "수준마다 설정 하나로 합칩니다 (2단계는 belief 수준만 다르게 둠)"
            )
    return {level: sorted(groups[level], key=lambda r: int(r.meta["seed"])) for level in LEVELS if level in groups}


def _main_scores(runs: Sequence[RunResult]) -> list[float]:
    scores = [_eval_score(run, MAIN_OPPONENT) for run in runs]
    if any(score is None for score in scores):
        raise AggregateError("2단계 실행의 eval.csv에 Smart 상대 결과가 없습니다 (주 지표, D-32)")
    return scores


def ablation_rows(groups: dict[str, list[RunResult]]) -> list[dict[str, str]]:
    rows = []
    for level, runs in groups.items():
        main = confidence_interval(_main_scores(runs))

        def side(opponent: str) -> str:
            values = [v for v in (_eval_score(run, opponent) for run in runs) if v is not None]
            return _fmt(mean(values)) if values else ""

        rows.append({
            "level": level, "config": runs[0].meta["config_name"], "n_seeds": str(main.n),
            "seeds": ";".join(str(run.meta["seed"]) for run in runs),
            "main_score": _fmt(main.mean), "main_seed_std": _fmt(main.std),
            "main_ci95_low": _fmt(main.low), "main_ci95_high": _fmt(main.high),
            "main_ci95_half_width": _fmt(main.half_width),
            "win_rate": _fmt(mean(_eval_score(run, MAIN_OPPONENT, "win_rate") for run in runs)),
            "random_score": side("Random"), "greedy_score": side("Greedy"),
        })
    return rows


def recovery_rows(groups: dict[str, list[RunResult]]) -> list[dict[str, str]]:
    if LEVEL_B0 not in groups or ORACLE_LEVEL not in groups:
        return []
    b0 = _main_scores(groups[LEVEL_B0])
    delta = welch_difference(_main_scores(groups[ORACLE_LEVEL]), b0)

    def row(quantity: str, estimate: float | None, difference: Difference, note: str = "") -> dict[str, str]:
        return {
            "quantity": quantity, "estimate": _fmt(estimate), "difference": _fmt(difference.estimate),
            "difference_ci95_low": _fmt(difference.low), "difference_ci95_high": _fmt(difference.high),
            "welch_df": "" if difference.df is None or math.isinf(difference.df) else _fmt(difference.df, 2),
            "note": note,
        }

    rows = [row("delta", delta.estimate, delta)]
    small = delta.contains_zero()
    for level in LEVELS[1:3]:   # B1, B2
        if level not in groups:
            continue
        numerator = welch_difference(_main_scores(groups[level]), b0)
        if small is None:
            rows.append(row(f"R_{level}", None, numerator, NO_DELTA_INTERVAL_NOTE))
        elif small:
            rows.append(row(f"R_{level}", None, numerator, SMALL_DELTA_NOTE))
        else:
            rows.append(row(f"R_{level}", numerator.estimate / delta.estimate, numerator))
    return rows


def _deal_means(runs: Sequence[RunResult]) -> dict[int, Fraction]:
    """평가 분배마다 Smart 상대 점수를 좌석 회전·시드에 걸쳐 정확한 분수로 평균낸다."""
    totals: dict[int, list[Fraction]] = defaultdict(list)
    for run in runs:
        per_deal: dict[int, list[int]] = defaultdict(list)
        with gzip.open(run.directory / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if row["opponent"] == MAIN_OPPONENT:
                    per_deal[int(row["deal_id"])].append(int(row["score"]))
        for deal, scores in per_deal.items():
            totals[deal].append(Fraction(sum(scores), len(scores)))
    return {deal: sum(values) / len(values) for deal, values in totals.items()}


def deal_distribution_rows(groups: dict[str, list[RunResult]]) -> list[dict[str, str]]:
    if LEVEL_B0 not in groups or ORACLE_LEVEL not in groups:
        return []
    oracle, b0 = _deal_means(groups[ORACLE_LEVEL]), _deal_means(groups[LEVEL_B0])
    deals = sorted(set(oracle) & set(b0))
    if not deals:
        return []
    differences = [oracle[deal] - b0[deal] for deal in deals]
    values = sorted(float(d) for d in differences)
    n = len(differences)
    return [{
        "n_deals": str(n), "mean": _fmt(mean(values)),
        "min": _fmt(values[0]), "p05": _fmt(_quantile(values, 0.05)), "p25": _fmt(_quantile(values, 0.25)),
        "p50": _fmt(_quantile(values, 0.5)), "p75": _fmt(_quantile(values, 0.75)),
        "p95": _fmt(_quantile(values, 0.95)), "max": _fmt(values[-1]),
        "oracle_higher": _fmt(sum(d > 0 for d in differences) / n),
        "equal": _fmt(sum(d == 0 for d in differences) / n),
        "oracle_lower": _fmt(sum(d < 0 for d in differences) / n),
    }]


def _accuracy_file(run: RunResult) -> Path:
    return run.directory / (PROBE_FILE if level_of(run.meta) == LEVEL_B0 else BELIEF_FILE)


def belief_accuracy_rows(groups: dict[str, list[RunResult]]) -> list[dict[str, str]]:
    rows = []
    for level, runs in groups.items():
        if level not in OWN_SOURCE:   # Oracle은 belief 출처가 없음
            continue
        # (출처, 맥락) → 시드별 "all" 행 값
        values: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
        for run in runs:
            for row in _read_csv(_accuracy_file(run)):
                if row["situation"] == "all" and row["tile_log_likelihood"]:
                    values[(row["source"], row["context"])].append(
                        (float(row["tile_log_likelihood"]), float(row["count_error"])))
        for source in sorted({source for source, _ in values}):
            selfplay, smart = values.get((source, "selfplay"), []), values.get((source, "smart"), [])

            def avg(items: list[tuple[float, float]], index: int) -> float | None:
                return mean(item[index] for item in items) if items else None

            def gap(index: int) -> str:
                a, b = avg(smart, index), avg(selfplay, index)
                return "" if a is None or b is None else _fmt(a - b)

            rows.append({
                "level": level, "source": source, "n_seeds": str(max(len(selfplay), len(smart))),
                "selfplay_tile_log_likelihood": _fmt(avg(selfplay, 0)),
                "smart_tile_log_likelihood": _fmt(avg(smart, 0)),
                "smart_minus_selfplay_tile_log_likelihood": gap(0),
                "selfplay_count_error": _fmt(avg(selfplay, 1)), "smart_count_error": _fmt(avg(smart, 1)),
                "smart_minus_selfplay_count_error": gap(1),
            })
    return rows


@dataclass
class _PhaseTotals:
    decisions: float = 0.0
    non_lead: float = 0.0
    passes: float = 0.0
    one_two: float = 0.0
    legal: float = 0.0
    agree: float = 0.0
    agree_decisions: float = 0.0
    belief_decisions: float = 0.0
    belief_log_likelihood: float = 0.0
    belief_count_error: float = 0.0

    def add_phase(self, row: dict[str, str]) -> None:
        decisions = int(row["decisions"])
        if not decisions:
            return
        self.decisions += decisions
        if row["situation"] != "lead":
            self.non_lead += decisions
            self.passes += float(row["pass_rate"]) * decisions
        self.one_two += float(row["one_two_rate"]) * decisions
        self.legal += int(row["one_two_legal_decisions"])
        if row["oracle_agreement"]:
            self.agree += float(row["oracle_agreement"]) * decisions
            self.agree_decisions += decisions

    def add_belief(self, row: dict[str, str]) -> None:
        decisions = int(row["decisions"])
        if decisions:
            self.belief_decisions += decisions
            self.belief_log_likelihood += float(row["tile_log_likelihood"]) * decisions
            self.belief_count_error += float(row["count_error"]) * decisions

    def rates(self) -> dict[str, str]:
        def ratio(count: float, total: float) -> str:
            return _fmt(count / total) if total else ""

        return {
            "decisions": str(round(self.decisions)), "pass_rate": ratio(self.passes, self.non_lead),
            "one_two_rate": ratio(self.one_two, self.decisions),
            "one_two_legal_decisions": str(round(self.legal)),
            "one_two_when_legal_rate": ratio(self.one_two, self.legal),
            "oracle_agreement": ratio(self.agree, self.agree_decisions),
            "smart_tile_log_likelihood": ratio(self.belief_log_likelihood, self.belief_decisions),
            "smart_count_error": ratio(self.belief_count_error, self.belief_decisions),
        }


def _cell_keys(cell: tuple[str, str, str]) -> list[tuple[str, str, str]]:
    """칸 하나가 더해지는 줄: 그 칸, 차원별 합계 3개, 전체."""
    keys = [cell]
    for index in range(3):
        keys.append(tuple(value if i == index else "all" for i, value in enumerate(cell)))
    keys.append(("all", "all", "all"))
    return keys


def _phase_totals(groups: dict[str, list[RunResult]]) -> dict[tuple[str, str, tuple[str, str, str]], _PhaseTotals]:
    totals: dict[tuple[str, str, tuple[str, str, str]], _PhaseTotals] = defaultdict(_PhaseTotals)
    for level, runs in groups.items():
        for run in runs:
            for row in _read_csv(run.directory / PHASE_FILE):
                cell = tuple(row[field] for field in CELL_FIELDS)
                for key in _cell_keys(cell):
                    totals[(level, row["opponent"], key)].add_phase(row)
            if level in OWN_SOURCE:
                for row in _read_csv(_accuracy_file(run)):
                    if (row["context"], row["source"]) == ("smart", OWN_SOURCE[level]) and row["situation"] != "all":
                        cell = tuple(row[field] for field in CELL_FIELDS)
                        for key in _cell_keys(cell):
                            totals[(level, MAIN_OPPONENT, key)].add_belief(row)
    return totals


def phase_rows(groups: dict[str, list[RunResult]], totals=None) -> list[dict[str, str]]:
    totals = _phase_totals(groups) if totals is None else totals
    rows = []
    for (level, opponent, cell), total in totals.items():
        rows.append({
            "level": level, "opponent": opponent, **dict(zip(CELL_FIELDS, cell)),
            "n_seeds": str(len(groups[level])), **total.rates(),
        })
    order = {level: i for i, level in enumerate(LEVELS)}
    rows.sort(key=lambda r: (order[r["level"]], r["opponent"], [r[f] == "all" for f in CELL_FIELDS],
                             [r[f] for f in CELL_FIELDS]))
    return rows


def h4_rows(groups: dict[str, list[RunResult]], totals=None) -> list[dict[str, str]]:
    totals = _phase_totals(groups) if totals is None else totals
    split: dict[tuple[str, str], list[_PhaseTotals]] = defaultdict(lambda: [_PhaseTotals(), _PhaseTotals()])
    for (level, opponent, cell), total in totals.items():
        if cell[1:] != ("all", "all") or cell[0] == "all":
            continue
        part = split[(level, opponent)][0 if cell[0] in LOW_TILES else 1]
        part.agree += total.agree
        part.agree_decisions += total.agree_decisions
    rows = []
    order = {level: i for i, level in enumerate(LEVELS)}
    for (level, opponent), (low, rest) in sorted(split.items(), key=lambda item: (order[item[0][0]], item[0][1])):
        low_rate = low.agree / low.agree_decisions if low.agree_decisions else None
        rest_rate = rest.agree / rest.agree_decisions if rest.agree_decisions else None
        rows.append({
            "level": level, "opponent": opponent,
            "low_decisions": str(round(low.agree_decisions)), "low_oracle_agreement": _fmt(low_rate),
            "rest_decisions": str(round(rest.agree_decisions)), "rest_oracle_agreement": _fmt(rest_rate),
            "low_minus_rest": "" if low_rate is None or rest_rate is None else _fmt(low_rate - rest_rate),
        })
    return rows


STAGE2_FILES = (
    ("stage2_ablation.csv", ABLATION_COLUMNS), ("stage2_recovery.csv", RECOVERY_COLUMNS),
    ("stage2_deal_distribution.csv", DEAL_COLUMNS), ("stage2_belief_accuracy.csv", BELIEF_COLUMNS),
    ("stage2_phase.csv", PHASE_COLUMNS), ("stage2_h4.csv", H4_COLUMNS),
)


def write_stage2_tables(results: Sequence[RunResult], out_dir: Path) -> list[str]:
    """2단계 표를 쓰고 쓴 파일 이름을 돌려준다. 2단계 실행이 없으면 아무것도 쓰지 않는다."""
    groups = _by_level(results)
    if not groups:
        return []
    totals = _phase_totals(groups)
    tables = (
        ablation_rows(groups), recovery_rows(groups), deal_distribution_rows(groups),
        belief_accuracy_rows(groups), phase_rows(groups, totals), h4_rows(groups, totals),
    )
    for (name, columns), rows in zip(STAGE2_FILES, tables):
        _write_csv(out_dir / name, rows, columns)
    return [name for name, _ in STAGE2_FILES]
