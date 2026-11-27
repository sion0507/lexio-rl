"""합치기: `results/` 아래 모든 실행을 읽어 표와 95% 신뢰구간을 만든다 (05-experiments.md 8절 흐름 5번, D-11).

누가 어느 컴퓨터에서 돌렸든 결과 형식만 같으면 합쳐진다.

만드는 파일 (기본 위치 runs/aggregate/, git에 안 올라감. 필요하면 --out으로 바꿈)
| 파일 | 내용 |
| --- | --- |
| per_run.csv | 실행 × 평가 상대마다 한 줄: 최종 평가 점수, 승률, 학습 시간 등 |
| summary.csv | 실험 × 설정 × 평가 상대마다 한 줄: 시드 평균과 95% 신뢰구간 |
| curves.csv | 학습 곡선을 시드끼리 평균낸 것 (라운드 수 × 상대) |
| summary.md | summary.csv를 사람이 읽기 쉬운 표로 |
| stage2_*.csv | 2단계 실행이 있을 때만: ablation·Δ·회수율·분배별 분포·belief 정확도·국면 표 (stage2_tables.py) |

신뢰구간 계산 (D-29: 학습 시드는 독립 표본)
- 시드마다 최종 평가의 평균 점수를 하나씩 얻는다: x_1, ..., x_n
- 평균 m = (x_1 + ... + x_n) / n, 표본 표준편차 s (n − 1로 나눔)
- 95% 신뢰구간 = m ± t(0.975, n − 1) × s / √n.  t는 자유도 n − 1의 t분포 값
  (시드 3개면 t = 4.303, 5개면 2.776. 시드가 적으면 구간이 넓어지는 이유)
- 시드가 1개면 신뢰구간을 낼 수 없어 빈칸으로 둔다

1단계 비교표, 기본 정책 선정(D-35)은 스펙 4에서 이 파일의 함수를 써서 추가한다.
2단계 표는 stage2_tables.py가 만든다(스펙 5-6). 2단계 실행에 phase.csv·belief.csv·probe.csv 중
그 수준이 쓰는 파일이 없으면 이유와 함께 건너뛴다.
"""

import csv
import math
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

from .paths import RepoPaths
from .results import EVALUATOR_HARNESS, CurvePoint, is_finished, missing_result_files, read_curve, read_meta

# t분포의 97.5% 지점 (양쪽 95% 신뢰구간용). 자유도 1~30. SciPy 없이 쓰려고 표로 둔다.
_T_975 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


def t_critical(df: int) -> float:
    """자유도 df인 t분포의 97.5% 지점. 30보다 크면 정규분포 값 1.96에 가깝게 근사."""
    if df < 1:
        raise ValueError("자유도는 1 이상이어야 합니다")
    return _T_975[df - 1] if df <= len(_T_975) else 1.96


@dataclass(frozen=True)
class Interval:
    n: int
    mean: float
    std: float | None            # 표본 표준편차 (n = 1이면 None)
    half_width: float | None     # 신뢰구간 반폭 (n = 1이면 None)

    @property
    def low(self) -> float | None:
        return None if self.half_width is None else self.mean - self.half_width

    @property
    def high(self) -> float | None:
        return None if self.half_width is None else self.mean + self.half_width


def confidence_interval(values: Sequence[float]) -> Interval:
    """값 목록(시드별 점수)의 평균과 95% 신뢰구간."""
    if not values:
        raise ValueError("값이 하나도 없습니다")
    n = len(values)
    if n == 1:
        return Interval(1, float(values[0]), None, None)
    s = stdev(values)
    return Interval(n, mean(values), s, t_critical(n - 1) * s / math.sqrt(n))


def select_base_policy(means: Mapping[str, float], delta: float, cost_order: Sequence[str]) -> tuple[str, list[str]]:
    """기본 정책 선정 (D-35): 주 지표 평균이 가장 높은 방법 대비 δ 안에 드는 후보 중 비용 순서가 가장 앞인 방법.

    "δ 안"은 (최고 평균 − 그 방법의 평균) ≤ δ. `cost_order`는 계산 비용이 낮은 순.
    (고른 방법, 비용 순서대로 늘어놓은 후보 목록)을 돌려준다.
    """
    if len(set(cost_order)) != len(cost_order) or set(means) != set(cost_order):
        raise ValueError("평균을 낸 방법과 비용 순서의 방법이 같아야 합니다")
    if not means or not delta >= 0:
        raise ValueError("방법이 하나 이상이고 δ ≥ 0이어야 합니다")
    best = max(means.values())
    candidates = [method for method in cost_order if best - means[method] <= delta]
    return candidates[0], candidates


@dataclass(frozen=True)
class RunResult:
    """결과 폴더 하나를 읽은 것."""

    directory: Path
    meta: dict
    eval_rows: list[dict[str, str]]


class AggregateError(ValueError):
    """합치면 틀린 숫자가 나오는 상황(같은 시드 중복 등)이라 표를 만들지 않을 때 내는 오류."""


# eval.csv에 꼭 있어야 하는 열 (스펙 2 하네스가 쓰는 열)
EVAL_REQUIRED_COLUMNS = ("opponent", "rounds", "mean_score", "score_std", "win_rate", "decision_time_seconds")
META_REQUIRED_KEYS = ("run_id", "experiment", "config_name", "seed", "finished_at")


def _check_run_folder(directory: Path) -> tuple[RunResult | None, str | None]:
    """폴더 하나가 합칠 수 있는 완료 결과인지 검사한다. (결과, 건너뛴 이유) 중 하나를 돌려준다."""
    missing = missing_result_files(directory)
    if missing:
        return None, f"{directory.name}: 결과 파일 없음 ({', '.join(missing)})"
    meta = read_meta(directory)
    lacking = [key for key in META_REQUIRED_KEYS if not meta.get(key) and meta.get(key) != 0]
    if not is_finished(meta) or lacking:
        why = f"status={meta.get('status')}" + (f", 빈 항목: {', '.join(lacking)}" if lacking else "")
        return None, f"{directory.name}: 완료되지 않은 실행 ({why})"
    # 빠른 확인 모드·가짜 평가 결과가 results/에 복사돼 들어와도 정식 결과로 합치지 않는다 (D-65, D-78)
    if meta.get("evaluator") != EVALUATOR_HARNESS or meta.get("config", {}).get("quick"):
        return None, f"{directory.name}: 정식 실행 결과가 아님 (evaluator={meta.get('evaluator')}, quick={meta.get('config', {}).get('quick')})"
    with (directory / "eval.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        absent = [column for column in EVAL_REQUIRED_COLUMNS if column not in (reader.fieldnames or ())]
        rows = list(reader)
    if absent:
        return None, f"{directory.name}: eval.csv에 필요한 열이 없음 ({', '.join(absent)})"
    if not rows:
        return None, f"{directory.name}: eval.csv가 비어 있음"
    try:
        for row in rows:
            for column in EVAL_REQUIRED_COLUMNS[1:]:
                float(row[column])
    except ValueError as exc:
        return None, f"{directory.name}: eval.csv에 숫자가 아닌 값이 있음 ({exc})"
    return RunResult(directory, meta, rows), None


# 실행 ID 모양(D-75: `<experiment>-<config>-s<seed>`). results/에는 스펙 2의 기록 폴더
# (`spec2-smart-freeze/` 등)도 있으므로, 이 모양이 아니고 meta.json도 없는 폴더는 실행 결과로 보지 않는다.
_RUN_ID_SHAPE = re.compile(r".+-s\d+")


def _is_other_record(directory: Path) -> bool:
    return not _RUN_ID_SHAPE.fullmatch(directory.name) and not (directory / "meta.json").exists()


def collect_results(results_dir: Path) -> tuple[list[RunResult], list[str]]:
    """results/ 아래 폴더를 모두 읽는다. 끝나지 않았거나 파일·열이 빠진 실행은 건너뛰고 이유를 모은다.

    같은 (실험, 설정, 시드)가 두 번 나오면 표본 수가 부풀려지므로 표를 만들지 않고 멈춘다.
    """
    found: list[RunResult] = []
    skipped: list[str] = []
    if not results_dir.is_dir():
        return found, [f"{results_dir} 폴더가 없습니다"]
    from .stage2_tables import missing_stage2_files   # stage2_tables가 이 모듈을 불러오므로 여기서 불러옴

    for directory in sorted(p for p in results_dir.iterdir() if p.is_dir() and not _is_other_record(p)):
        result, reason = _check_run_folder(directory)
        if result is not None and (stage2_missing := missing_stage2_files(result)):
            result, reason = None, f"{directory.name}: 2단계 결과 파일 없음 ({', '.join(stage2_missing)})"
        if result is None:
            skipped.append(reason)
        else:
            found.append(result)

    seen: dict[tuple[str, str, int], str] = {}
    duplicates = []
    for result in found:
        key = (result.meta["experiment"], result.meta["config_name"], int(result.meta["seed"]))
        if key in seen:
            duplicates.append(f"{key[0]}/{key[1]} 시드 {key[2]}: {seen[key]}, {result.directory.name}")
        seen.setdefault(key, result.directory.name)
    if duplicates:
        raise AggregateError("같은 실험·설정·시드의 결과가 두 번 있습니다. 하나만 남긴 뒤 다시 합치세요:\n  - " + "\n  - ".join(duplicates))
    return found, skipped


def _fmt(value: float | None, digits: int = 4) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def per_run_rows(results: Iterable[RunResult]) -> list[dict[str, str]]:
    rows = []
    for result in results:
        meta = result.meta
        for row in result.eval_rows:
            rows.append({
                "run_id": meta["run_id"],
                "experiment": meta["experiment"],
                "config": meta["config_name"],
                "seed": str(meta["seed"]),
                "owner": meta.get("owner", ""),
                "opponent": row["opponent"],
                "rounds": row["rounds"],
                "mean_score": row["mean_score"],
                "score_std": row["score_std"],
                "win_rate": row["win_rate"],
                "decision_time_seconds": row["decision_time_seconds"],
                "total_train_seconds": str(meta.get("total_train_seconds", "")),
                "device": meta.get("device", ""),
                "git_commit": meta.get("git", {}).get("commit", ""),
            })
    return rows


def summary_rows(results: Iterable[RunResult]) -> list[dict[str, str]]:
    """실험 × 설정 × 상대로 묶어 시드 평균과 95% 신뢰구간을 낸다."""
    groups: dict[tuple[str, str, str], list[tuple[int, float, float]]] = defaultdict(list)
    for result in results:
        meta = result.meta
        for row in result.eval_rows:
            key = (meta["experiment"], meta["config_name"], row["opponent"])
            groups[key].append((int(meta["seed"]), float(row["mean_score"]), float(row["win_rate"])))

    rows = []
    for (experiment, config, opponent), items in sorted(groups.items()):
        seeds = [seed for seed, _, _ in items]
        score = confidence_interval([score for _, score, _ in items])
        win = confidence_interval([win for _, _, win in items])
        rows.append({
            "experiment": experiment,
            "config": config,
            "opponent": opponent,
            "n_seeds": str(score.n),
            "seeds": ";".join(map(str, sorted(seeds))),
            "mean_score": _fmt(score.mean),
            "seed_std": _fmt(score.std),
            "ci95_low": _fmt(score.low),
            "ci95_high": _fmt(score.high),
            "ci95_half_width": _fmt(score.half_width),
            "win_rate": _fmt(win.mean),
            "win_rate_ci95_half_width": _fmt(win.half_width),
        })
    return rows


def curve_rows(results: Iterable[RunResult]) -> list[dict[str, str]]:
    """학습 곡선을 같은 (실험, 설정, 상대, 라운드 수)끼리 시드 평균낸다. 점수·승률·belief 정확도를 모두 남긴다."""
    groups: dict[tuple[str, str, str, int], list[CurvePoint]] = defaultdict(list)
    for result in results:
        meta = result.meta
        for point in read_curve(result.directory):
            groups[(meta["experiment"], meta["config_name"], point.opponent, point.rounds)].append(point)
    rows = []
    for (experiment, config, opponent, rounds), points in sorted(groups.items()):
        score = confidence_interval([p.mean_score for p in points])
        win = confidence_interval([p.win_rate for p in points])
        accuracies = [p.belief_accuracy for p in points if p.belief_accuracy is not None]
        accuracy = confidence_interval(accuracies) if len(accuracies) == len(points) else None
        rows.append({
            "experiment": experiment, "config": config, "opponent": opponent, "rounds": str(rounds),
            "n_seeds": str(score.n),
            "mean_score": _fmt(score.mean), "mean_score_ci95_half_width": _fmt(score.half_width),
            "win_rate": _fmt(win.mean), "win_rate_ci95_half_width": _fmt(win.half_width),
            "belief_accuracy": _fmt(accuracy.mean) if accuracy else "",
            "belief_accuracy_ci95_half_width": _fmt(accuracy.half_width) if accuracy else "",
        })
    return rows


def _write_csv(path: Path, rows: list[dict[str, str]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 엑셀에서 한글이 안 깨지도록 BOM을 붙인다.
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "(합칠 결과가 없습니다)\n"
    header = "| 실험 | 설정 | 상대 | 시드 수 | 평균 점수 | 95% 신뢰구간 | 승률 |\n| --- | --- | --- | --- | --- | --- | --- |\n"
    body = ""
    for row in rows:
        ci = f"[{row['ci95_low']}, {row['ci95_high']}]" if row["ci95_low"] else "(시드 1개)"
        body += (
            f"| {row['experiment']} | {row['config']} | {row['opponent']} | {row['n_seeds']} | "
            f"{row['mean_score']} | {ci} | {row['win_rate']} |\n"
        )
    return header + body


PER_RUN_COLUMNS = (
    "run_id", "experiment", "config", "seed", "owner", "opponent", "rounds", "mean_score", "score_std",
    "win_rate", "decision_time_seconds", "total_train_seconds", "device", "git_commit",
)
SUMMARY_COLUMNS = (
    "experiment", "config", "opponent", "n_seeds", "seeds", "mean_score", "seed_std",
    "ci95_low", "ci95_high", "ci95_half_width", "win_rate", "win_rate_ci95_half_width",
)
CURVE_SUMMARY_COLUMNS = (
    "experiment", "config", "opponent", "rounds", "n_seeds",
    "mean_score", "mean_score_ci95_half_width", "win_rate", "win_rate_ci95_half_width",
    "belief_accuracy", "belief_accuracy_ci95_half_width",
)


def aggregate(results_dir: Path, out_dir: Path) -> tuple[list[dict[str, str]], list[str]]:
    """합치기 전체. (요약 표 줄들, 건너뛴 실행 목록)을 돌려준다."""
    from .stage2_tables import STAGE2_FILES, write_stage2_tables

    results, skipped = collect_results(results_dir)
    summary = summary_rows(results)
    _write_csv(out_dir / "per_run.csv", per_run_rows(results), PER_RUN_COLUMNS)
    _write_csv(out_dir / "summary.csv", summary, SUMMARY_COLUMNS)
    _write_csv(out_dir / "curves.csv", curve_rows(results), CURVE_SUMMARY_COLUMNS)
    (out_dir / "summary.md").write_text(markdown_table(summary), encoding="utf-8")
    # 이전 합치기의 2단계 표가 남아 지금 결과로 오해되지 않게 지운 뒤 다시 쓴다.
    for name, _ in STAGE2_FILES:
        (out_dir / name).unlink(missing_ok=True)
    write_stage2_tables(results, out_dir)
    return summary, skipped


def main_aggregate(out: str | None) -> int:
    paths = RepoPaths.discover()
    # 상대 경로는 명령을 친 폴더가 아니라 저장소 루트 기준 (paths.py 규칙)
    out_dir = paths.resolve_user_path(out) if out else paths.runs / "aggregate"
    try:
        summary, skipped = aggregate(paths.results, out_dir)
    except AggregateError as exc:
        print(f"[lexio-exp] 합칠 수 없습니다: {exc}", file=sys.stderr)
        return 2
    print(markdown_table(summary))
    for reason in skipped:
        print(f"[lexio-exp] 건너뜀: {reason}")
    stage2 = sorted(p.name for p in out_dir.glob("stage2_*.csv"))
    print(f"[lexio-exp] 표를 {out_dir}에 썼습니다 (per_run.csv, summary.csv, curves.csv, summary.md"
          + (", " + ", ".join(stage2) if stage2 else "") + ")")
    return 0
