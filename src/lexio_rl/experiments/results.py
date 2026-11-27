"""git에 올리는 결과 요약 파일 쓰기: `meta.json`, `curve.csv` (05-experiments.md 8절 "결과 형식").

`eval.csv`, `eval_deals.csv.gz`는 스펙 2의 평가 하네스가 직접 쓴다 (evaluation_adapter.py).
`phase.csv`, `probe.csv`는 스펙 5에서 추가한다.

| 파일 | 내용 |
| --- | --- |
| meta.json | 실행 ID, 실험 이름, 설정 전체, 시드, 담당자·실행한 사람, git commit과 커밋 안 한 변경, 주요 패키지 버전, 평가기, 장치, OS, 시작·종료 시각, 이어서 돌린 시점, 총 학습 시간 (D-76) |
| curve.csv | 학습 곡선: 학습 라운드 수, 평가 상대별 평균 점수, 승률, belief 정확도(있으면) |
"""

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

META_FILE = "meta.json"
CURVE_FILE = "curve.csv"
EVAL_FILE = "eval.csv"
EVAL_DEALS_FILE = "eval_deals.csv.gz"

# meta.json의 status 값
META_RUNNING = "running"
META_INTERRUPTED = "interrupted"
META_FINISHED = "finished"

# meta.json의 evaluator 값. 정식 결과로 합치는 것은 EVALUATOR_HARNESS뿐이다 (D-65, D-78).
EVALUATOR_HARNESS = "harness"
EVALUATOR_FAKE = "fake"

# curve.csv의 열. belief_accuracy는 belief 정확도를 내는 실행(B1 기준선·B2 분류 모델, D-102, 이후 B3)만 채우고
# 나머지(1단계·Oracle, 0라운드 점)는 빈칸.
CURVE_COLUMNS = (
    "rounds", "opponent", "eval_rounds", "mean_score", "score_std", "win_rate", "belief_accuracy",
)


def now_iso() -> str:
    """지금 시각을 '2026-11-19T09:00:00+00:00' 같은 형식으로 (UTC 기준이라 컴퓨터 시간대와 무관)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_meta(directory: Path, meta: dict[str, Any]) -> Path:
    """meta.json을 쓴다. 사람이 읽기 쉽게 들여쓰기하고 한글을 그대로 둔다."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / META_FILE
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def read_meta(directory: Path) -> dict[str, Any]:
    return json.loads((directory / META_FILE).read_text(encoding="utf-8"))


def read_meta_if_any(directory: Path) -> dict[str, Any] | None:
    """meta.json이 있으면 읽고, 없으면 None."""
    return read_meta(directory) if (directory / META_FILE).is_file() else None


def is_finished(meta: dict[str, Any] | None) -> bool:
    """결과 폴더(meta.json) 기준으로 완료인지: 실행기가 끝에 status와 finished_at을 함께 쓴다.
    list·status의 결과 표시, 실행기의 덮어쓰기 방지, 합치기가 이 함수를 같이 쓴다.
    (선행 조건은 결과 폴더가 아니라 최종 체크포인트로 판정한다, D-66)"""
    return bool(meta) and meta.get("status") == META_FINISHED and bool(meta.get("finished_at"))


@dataclass(frozen=True)
class CurvePoint:
    """학습 곡선의 점 하나: '학습 rounds 라운드 시점에 opponent 상대로 평가한 결과'."""

    rounds: int
    opponent: str
    eval_rounds: int
    mean_score: float
    score_std: float
    win_rate: float
    belief_accuracy: float | None = None

    def to_row(self) -> dict[str, str]:
        return {
            "rounds": str(self.rounds),
            "opponent": self.opponent,
            "eval_rounds": str(self.eval_rounds),
            "mean_score": repr(float(self.mean_score)),
            "score_std": repr(float(self.score_std)),
            "win_rate": repr(float(self.win_rate)),
            "belief_accuracy": "" if self.belief_accuracy is None else repr(float(self.belief_accuracy)),
        }


def read_curve(directory: Path) -> list[CurvePoint]:
    path = directory / CURVE_FILE
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return [
            CurvePoint(
                rounds=int(row["rounds"]),
                opponent=row["opponent"],
                eval_rounds=int(row["eval_rounds"]),
                mean_score=float(row["mean_score"]),
                score_std=float(row["score_std"]),
                win_rate=float(row["win_rate"]),
                belief_accuracy=float(row["belief_accuracy"]) if row["belief_accuracy"] else None,
            )
            for row in csv.DictReader(file)
        ]


def write_curve(directory: Path, points: Iterable[CurvePoint]) -> Path:
    """curve.csv 전체를 다시 쓴다 (점 수가 많아야 수백 개라 매번 다시 써도 빠름).

    이어서 돌리기에서 "마지막 체크포인트 이후의 점"을 버리기 쉽도록 덧붙이기 대신 전체 쓰기를 쓴다.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CURVE_FILE
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CURVE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(point.to_row() for point in points)
    temporary.replace(path)
    return path


def missing_result_files(directory: Path, required: Sequence[str] = (META_FILE, CURVE_FILE, EVAL_FILE, EVAL_DEALS_FILE)) -> list[str]:
    """결과 폴더에 빠진 파일 이름 목록 (빈 목록이면 형식이 다 갖춰짐)."""
    return [name for name in required if not (directory / name).is_file()]
