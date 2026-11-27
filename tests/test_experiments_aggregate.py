"""스펙 3 `aggregate` 명령: 완료된 결과만 합치고, 틀린 숫자가 나올 상황이면 멈춘다."""

import csv
import json
import math
import shutil

import pytest

from experiment_repo import install_stub_harness
from lexio_rl.experiments.aggregate import confidence_interval, select_base_policy, t_critical


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture
def two_seeds(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    for run_id in ("A-tiny-s0", "A-tiny-s1"):
        assert repo.cli("run", run_id)[0] == 0
    return repo


def test_aggregate_writes_tables_relative_to_repo_root(two_seeds, monkeypatch, tmp_path):
    repo = two_seeds
    monkeypatch.chdir(tmp_path)                       # 저장소 밖에서 실행해도
    code, out, err = repo.cli("aggregate", "--out", "표 (합본)")
    assert code == 0, err
    out_dir = repo.root / "표 (합본)"                  # --out은 저장소 루트 기준
    summary = read_table(out_dir / "summary.csv")
    rows = {row["opponent"]: row for row in summary}
    assert set(rows) == {"Random", "Smart"}
    assert rows["Random"]["n_seeds"] == "2" and rows["Random"]["seeds"] == "0;1"
    assert rows["Random"]["ci95_half_width"]
    assert len(read_table(out_dir / "per_run.csv")) == 4
    assert "| A | tiny | Random | 2 |" in (out_dir / "summary.md").read_text(encoding="utf-8")


def test_curves_keep_score_win_rate_and_belief_columns(two_seeds):
    repo = two_seeds
    assert repo.cli("aggregate")[0] == 0
    curves = read_table(repo.root / "runs" / "aggregate" / "curves.csv")
    assert {row["rounds"] for row in curves} == {"0", "2", "4", "6"}
    first = curves[0]
    for column in ("mean_score", "mean_score_ci95_half_width", "win_rate", "win_rate_ci95_half_width", "belief_accuracy"):
        assert column in first
    assert first["n_seeds"] == "2" and first["belief_accuracy"] == ""


def test_incomplete_or_broken_folders_are_skipped_with_reasons(two_seeds):
    repo = two_seeds
    unfinished = repo.result("A-tiny-s1") / "meta.json"
    meta = json.loads(unfinished.read_text(encoding="utf-8"))
    meta.update(status="running", finished_at=None)
    unfinished.write_text(json.dumps(meta), encoding="utf-8")
    missing = repo.root / "results" / "X-missing-s0"
    missing.mkdir()
    (missing / "meta.json").write_text("{}", encoding="utf-8")

    code, out, _ = repo.cli("aggregate")
    assert code == 0
    assert "건너뜀: A-tiny-s1: 완료되지 않은 실행" in out
    assert "건너뜀: X-missing-s0: 결과 파일 없음 (curve.csv, eval.csv, eval_deals.csv.gz)" in out
    summary = read_table(repo.root / "runs" / "aggregate" / "summary.csv")
    assert {row["n_seeds"] for row in summary} == {"1"}


def test_other_spec_record_folders_are_not_listed(two_seeds):
    """스펙 2의 기록 폴더(results/spec2-smart-freeze/ 등)는 실행 결과가 아니므로 건너뜀 목록에도 안 나온다."""
    repo = two_seeds
    (repo.root / "results" / "spec2-smart-freeze").mkdir()
    (repo.root / "results" / "spec2-smart-freeze" / "README.md").write_text("기록", encoding="utf-8")
    code, out, _ = repo.cli("aggregate")
    assert code == 0 and "spec2-smart-freeze" not in out


def test_eval_with_missing_column_is_skipped_not_crashing(two_seeds):
    repo = two_seeds
    eval_csv = repo.result("A-tiny-s1") / "eval.csv"
    lines = eval_csv.read_text(encoding="utf-8").splitlines()
    eval_csv.write_text("\n".join(line.rsplit(",", 1)[0] for line in lines) + "\n", encoding="utf-8")
    code, out, _ = repo.cli("aggregate")
    assert code == 0
    assert "A-tiny-s1: eval.csv에 필요한 열이 없음 (decision_time_seconds)" in out


def test_duplicate_seed_stops_aggregation(two_seeds):
    repo = two_seeds
    shutil.copytree(repo.result("A-tiny-s0"), repo.root / "results" / "A-tiny-s0-copy")
    code, _, err = repo.cli("aggregate")
    assert code == 2
    assert "A/tiny 시드 0" in err and "A-tiny-s0-copy" in err
    assert not (repo.root / "runs" / "aggregate" / "summary.csv").exists()


def test_aggregate_without_results_is_empty_not_an_error(repo):
    code, out, _ = repo.cli("aggregate")
    assert code == 0 and "합칠 결과가 없습니다" in out


# ---------------------------------------------------------------- 신뢰구간 계산 (D-11, D-29)


def test_t_table_matches_known_values():
    assert t_critical(1) == 12.706 and t_critical(2) == 4.303 and t_critical(4) == 2.776
    assert t_critical(30) == 2.042 and t_critical(100) == 1.96
    with pytest.raises(ValueError):
        t_critical(0)


def test_confidence_interval_formula():
    interval = confidence_interval([1.0, 2.0, 3.0])
    assert interval.n == 3 and interval.mean == 2.0 and interval.std == 1.0
    assert math.isclose(interval.half_width, 4.303 / math.sqrt(3))
    single = confidence_interval([5.0])
    assert single.half_width is None and single.low is None


def test_quick_results_copied_into_results_are_not_aggregated(two_seeds):
    repo = two_seeds
    assert repo.cli("run", "C-tiny-s0", "--quick")[0] == 0
    shutil.copytree(repo.root / "runs" / "quick" / "C-tiny-s0", repo.root / "results" / "C-tiny-s0", ignore=shutil.ignore_patterns("logs"))
    code, out, _ = repo.cli("aggregate")
    assert code == 0
    assert "건너뜀: C-tiny-s0: 정식 실행 결과가 아님" in out
    assert {row["experiment"] for row in read_table(repo.root / "runs" / "aggregate" / "summary.csv")} == {"A"}


def test_base_policy_separates_candidates_inside_and_outside_delta():
    # C가 가장 싸지만 최고(A)보다 δ 넘게 낮아 빠지고, δ 안의 B·A 중 더 싼 B를 고름 (D-35)
    means = {"A": 1.0, "B": 0.95, "C": 0.5}
    assert select_base_policy(means, 0.1, ["C", "B", "A"]) == ("B", ["B", "A"])
    assert select_base_policy(means, 0.0, ["C", "B", "A"]) == ("A", ["A"])
    assert select_base_policy(means, 1.0, ["C", "B", "A"]) == ("C", ["C", "B", "A"])
    # 경계(차이 = δ)는 δ 안으로 봄
    assert select_base_policy({"A": 1.0, "B": 0.75}, 0.25, ["B", "A"]) == ("B", ["B", "A"])


def test_base_policy_rejects_mismatched_methods_or_negative_delta():
    with pytest.raises(ValueError):
        select_base_policy({"A": 1.0}, 0.1, ["A", "B"])
    with pytest.raises(ValueError):
        select_base_policy({"A": 1.0, "B": 0.5}, 0.1, ["A", "A"])
    with pytest.raises(ValueError):
        select_base_policy({"A": 1.0}, -0.1, ["A"])
