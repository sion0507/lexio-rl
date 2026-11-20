"""스펙 3-3: 결과 요약 파일과 상세 로그 기록."""

import csv
from pathlib import Path

from lexio_rl.experiments.recorder import CsvRecorder
from lexio_rl.experiments.results import (
    CURVE_COLUMNS,
    CurvePoint,
    missing_result_files,
    read_curve,
    read_meta,
    write_curve,
    write_meta,
)


def test_meta_round_trips_korean_text(tmp_path: Path) -> None:
    write_meta(tmp_path, {"run_id": "A", "owner": "이영경", "seed": 2**64 - 1})
    assert read_meta(tmp_path) == {"run_id": "A", "owner": "이영경", "seed": 2**64 - 1}
    assert "이영경" in (tmp_path / "meta.json").read_text(encoding="utf-8")


def test_curve_has_the_fixed_columns_and_round_trips(tmp_path: Path) -> None:
    points = [
        CurvePoint(10, "Random", 3, 1.5, 2.0, 0.25),
        CurvePoint(10, "Smart", 3, -0.5, 1.0, 0.0, belief_accuracy=0.7),
    ]
    write_curve(tmp_path, points)
    with (tmp_path / "curve.csv").open(encoding="utf-8") as file:
        assert tuple(next(csv.reader(file))) == CURVE_COLUMNS
    assert read_curve(tmp_path) == points


def test_missing_result_files_lists_what_is_absent(tmp_path: Path) -> None:
    write_meta(tmp_path, {})
    assert missing_result_files(tmp_path) == ["curve.csv", "eval.csv", "eval_deals.csv.gz"]


def test_csv_recorder_appends_long_format_and_truncates_on_resume(tmp_path: Path) -> None:
    recorder = CsvRecorder(tmp_path)
    recorder.log(10, {"loss": 0.5, "entropy": 1.0})
    recorder.log(20, {"loss": float("nan")})
    recorder.close()

    # 10라운드 체크포인트에서 이어서 돌리면 20라운드 줄은 지우고 다시 씀
    recorder = CsvRecorder(tmp_path, truncate_after=10)
    recorder.log(20, {"loss": 0.25})
    recorder.close()
    with (tmp_path / "train_log.csv").open(encoding="utf-8") as file:
        rows = list(csv.reader(file))
    assert rows == [
        ["rounds", "key", "value"],
        ["10", "loss", "0.5"],
        ["10", "entropy", "1.0"],
        ["20", "loss", "0.25"],
    ]
