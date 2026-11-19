"""스펙 3-6: 합치기 스크립트와 명령줄."""

import csv
import math
from pathlib import Path

import pytest

from lexio_rl.experiments import cli
from lexio_rl.experiments.aggregate import aggregate, confidence_interval, t_critical
from lexio_rl.experiments.results import CurvePoint, write_curve, write_meta


def fake_result(results: Path, run_id: str, experiment: str, seed: int, scores: dict[str, float], status: str = "finished") -> None:
    """예시 결과 폴더 하나를 손으로 만든다."""
    directory = results / run_id
    write_meta(directory, {
        "run_id": run_id, "experiment": experiment, "config_name": "cfg", "seed": seed,
        "owner": "", "status": status, "total_train_seconds": 1.0, "device": "cpu", "git": {"commit": "abc"},
    })
    with (directory / "eval.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("agent", "opponent", "rounds", "mean_score", "score_std", "win_rate", "decision_time_seconds"))
        for opponent, score in scores.items():
            writer.writerow(("X", opponent, 30, score, 1.0, 0.5, 0.001))
    write_curve(directory, [CurvePoint(0, "Smart", 3, score / 2, 1.0, 0.5) for score in scores.values()][:1])


def test_t_critical_values_and_interval_formula() -> None:
    assert t_critical(2) == 4.303 and t_critical(4) == 2.776 and t_critical(100) == 1.96
    interval = confidence_interval([1.0, 2.0, 3.0])
    assert interval.mean == 2.0 and interval.std == 1.0
    assert math.isclose(interval.half_width, 4.303 / math.sqrt(3))
    single = confidence_interval([5.0])
    assert single.half_width is None and single.low is None


def test_aggregate_groups_seeds_and_skips_unfinished_runs(tmp_path: Path) -> None:
    results = tmp_path / "results"
    fake_result(results, "A-s0", "A", 0, {"Smart": 1.0, "Random": 10.0})
    fake_result(results, "A-s1", "A", 1, {"Smart": 2.0, "Random": 12.0})
    fake_result(results, "A-s2", "A", 2, {"Smart": 3.0, "Random": 14.0})
    fake_result(results, "B-s0", "B", 0, {"Smart": -1.0})
    fake_result(results, "C-s0", "C", 0, {"Smart": 99.0}, status="running")
    (results / "empty").mkdir()

    summary, skipped = aggregate(results, tmp_path / "out")
    by_key = {(row["experiment"], row["opponent"]): row for row in summary}
    smart = by_key[("A", "Smart")]
    assert (smart["n_seeds"], smart["seeds"], smart["mean_score"]) == ("3", "0;1;2", "2.0000")
    assert float(smart["ci95_half_width"]) == pytest.approx(4.303 / math.sqrt(3), abs=1e-4)
    assert by_key[("B", "Smart")]["ci95_low"] == ""        # 시드 1개면 신뢰구간 빈칸
    assert ("C", "Smart") not in by_key
    assert any("C-s0" in reason for reason in skipped) and any("empty" in reason for reason in skipped)

    out = tmp_path / "out"
    assert {p.name for p in out.iterdir()} == {"per_run.csv", "summary.csv", "curves.csv", "summary.md"}
    with (out / "per_run.csv").open(encoding="utf-8-sig") as file:
        assert len(list(csv.DictReader(file))) == 7          # A 3시드 × 2상대 + B 1
    with (out / "curves.csv").open(encoding="utf-8-sig") as file:
        curve = [row for row in csv.DictReader(file) if row["experiment"] == "A"]
    assert curve[0]["n_seeds"] == "3"
    assert "| A | cfg | Smart | 3 |" in (out / "summary.md").read_text(encoding="utf-8")


def test_cli_quick_run_list_status_and_aggregate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from test_experiments_runner import make_repo

    paths = make_repo(tmp_path)
    monkeypatch.setenv("LEXIO_ROOT", str(paths.root))
    monkeypatch.delenv("LEXIO_CHECKPOINT_DIR", raising=False)

    assert cli.main(["status", "A-s1", "실행중", "--owner", "이영경"]) == 0
    assert cli.main(["status", "A-s1", "끝"]) == 2
    assert cli.main(["run", "A-s1", "--quick"]) == 0
    assert (paths.runs / "quick" / "A-s1" / "eval.csv").is_file()
    assert cli.main(["run", "B-s0"]) == 2                     # 선행 실행 A-s0이 아직 없음
    assert "A-s0" in capsys.readouterr().err
    assert cli.main(["run", "nothing"]) == 2

    capsys.readouterr()
    assert cli.main(["list"]) == 0
    listing = capsys.readouterr().out
    assert "A-s1" in listing and "이영경" in listing and "대기: A-s0" in listing
    assert cli.main(["aggregate"]) == 0
    assert (paths.runs / "aggregate" / "summary.csv").is_file()
