"""Spec 5-6 (#46): stage-2 tables from hand-made result folders (D-46, D-108)."""
import csv
import gzip
import json
import math
from pathlib import Path

import pytest

from lexio_rl.experiments.aggregate import AggregateError, aggregate
from lexio_rl.experiments.results import CurvePoint, write_curve
from lexio_rl.experiments.stage2_tables import welch_difference
from lexio_rl.stage2_names import BELIEF_FILE_COLUMNS as BELIEF_COLUMNS
from lexio_rl.stage2_names import PHASE_FILE_COLUMNS as PHASE_COLUMNS

CONFIG = {
    "B0": ("S2-B0", "s2-b0", {"trainer": "b0_probe", "trainer_options": {}}),
    "B1": ("S2-B1", "s2-b1", {"trainer": "mc_q", "trainer_options": {"belief_level": "b1"}}),
    "B2": ("S2-B2", "s2-b2", {"trainer": "mc_q", "trainer_options": {"belief_level": "b2"}}),
    "Oracle": ("S2-Oracle", "s2-oracle", {"trainer": "mc_q", "trainer_options": {"belief_level": "oracle"}}),
    None: ("S1-MC", "mcq-main", {"trainer": "mc_q", "trainer_options": {}}),
}


def write_csv(path: Path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def phase_row(cell, decisions, pass_rate, one_two, legal, when, agree, opponent="Smart"):
    return dict(zip(PHASE_COLUMNS, ("X", opponent, *cell, str(decisions), pass_rate, one_two, str(legal), when, agree)))


def belief_row(context, source, cell, decisions, log_likelihood, error):
    return dict(zip(BELIEF_COLUMNS, ("X", context, source, *cell, str(decisions), log_likelihood, error)))


CELL_A = ("1", "floor1", "yes")
CELL_B = ("7+", "lead", "no")
ALL = ("all", "all", "all")


def write_run(results: Path, level, seed, smart, deal_scores=None, *, phase=None, belief=None,
              config_name=None, skip=(), experiment=None, quick=False):
    default_experiment, config, settings = CONFIG[level]
    experiment = experiment or default_experiment
    config_name = config_name or config
    run_id = f"{experiment}-{config_name}-s{seed}"
    folder = results / run_id
    folder.mkdir(parents=True)
    meta = {"run_id": run_id, "experiment": experiment, "config_name": config_name, "seed": seed,
            "status": "finished", "finished_at": "2026-12-01T00:00:00+00:00", "evaluator": "harness",
            "config": {**settings, "quick": quick}}
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    write_curve(folder, [CurvePoint(0, "Smart", 3, 0.0, 0.0, 0.0, None)])
    write_csv(folder / "eval.csv",
              ("agent", "opponent", "rounds", "mean_score", "score_std", "win_rate", "decision_time_seconds"),
              [{"agent": "X", "opponent": o, "rounds": "9", "mean_score": str(score), "score_std": "1",
                "win_rate": "0.3", "decision_time_seconds": "0.001"}
               for o, score in (("Random", smart + 10), ("Greedy", smart + 5), ("Smart", smart))])
    deal_scores = deal_scores or {0: 0}
    rows = ["deal_id,seat,agent,opponent,score,rank,decision_count,decision_time_ns"]
    rows += [f"{deal},{seat},X,Smart,{score},1,1,0" for deal, score in deal_scores.items() for seat in range(3)]
    with gzip.open(folder / "eval_deals.csv.gz", "wt", encoding="utf-8", newline="") as file:
        file.write("\n".join(rows) + "\n")
    if "phase.csv" not in skip:
        write_csv(folder / "phase.csv", PHASE_COLUMNS, phase or [phase_row(CELL_B, 5, "", "0.0", 0, "", "0.5")])
    if level in ("B0", "B1", "B2") and not {"probe.csv", "belief.csv"} & set(skip):
        name = "probe.csv" if level == "B0" else "belief.csv"
        source = {"B0": "b0_probe", "B1": "b1_baseline", "B2": "b2_classifier"}[level]
        write_csv(folder / name, BELIEF_COLUMNS, belief or [
            belief_row("selfplay", source, ALL, 9, "-1.0", "0.5"), belief_row("smart", source, ALL, 9, "-1.5", "0.5")])
    return folder


def read(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture
def full(tmp_path):
    results = tmp_path / "results"
    b0_phase = [phase_row(CELL_A, 10, "0.5", "0.2", 5, "0.4", "0.3"),
                phase_row(CELL_B, 30, "", "0.0", 0, "", "0.9")]
    b0_probe = [belief_row("selfplay", "b0_probe", ALL, 100, "-1.0", "0.5"),
                belief_row("smart", "b0_probe", ALL, 40, "-1.2", "0.7"),
                belief_row("smart", "b0_probe", CELL_A, 10, "-2.0", "0.9"),
                belief_row("smart", "b0_probe", CELL_B, 30, "-1.0", "0.6")]
    for seed, score in zip((200, 201, 202), (0, 1, 2)):
        write_run(results, "B0", seed, score, {0: 0, 1: 1, 2: 2}, phase=b0_phase, belief=b0_probe)
    for seed, score in zip((1, 2, 3), (5, 6, 7)):
        write_run(results, "Oracle", seed, score, {0: 1, 1: 2, 2: 2})
    for seed, score in zip((1, 2, 3), (1, 2, 3)):
        write_run(results, "B1", seed, score)
    for seed, score in zip((1, 2, 3), (2, 3, 4)):
        write_run(results, "B2", seed, score)
    write_run(results, None, 200, 0.5)           # a stage-1 run is not part of stage-2 tables
    out = tmp_path / "out"
    _, skipped = aggregate(results, out)
    assert skipped == []
    return out


def by(rows, **keys):
    return next(row for row in rows if all(row[k] == v for k, v in keys.items()))


def test_ablation_by_level(full):
    rows = read(full / "stage2_ablation.csv")
    assert [row["level"] for row in rows] == ["B0", "B1", "B2", "Oracle"]
    b0 = by(rows, level="B0")
    half = 4.303 / math.sqrt(3)                       # t(0.975, 2) x s / sqrt(n), s = 1
    assert (b0["n_seeds"], b0["seeds"], b0["config"]) == ("3", "200;201;202", "s2-b0")
    assert float(b0["main_score"]) == 1 and float(b0["main_ci95_half_width"]) == pytest.approx(half, abs=1e-4)
    assert float(b0["random_score"]) == 11 and float(b0["greedy_score"]) == 6 and float(b0["win_rate"]) == 0.3


def test_delta_welch_interval_and_recovery(full):
    rows = read(full / "stage2_recovery.csv")
    delta = by(rows, quantity="delta")
    # Welch: variances 1 and 1, n = 3 each -> se^2 = 2/3, df = 4, t = 2.776.
    half = 2.776 * math.sqrt(2 / 3)
    assert float(delta["estimate"]) == 5 and float(delta["welch_df"]) == 4
    assert float(delta["difference_ci95_low"]) == pytest.approx(5 - half, abs=1e-4)
    r1, r2 = by(rows, quantity="R_B1"), by(rows, quantity="R_B2")
    assert float(r1["estimate"]) == pytest.approx(0.2) and float(r2["estimate"]) == pytest.approx(0.4)
    assert float(r1["difference"]) == 1 and float(r1["difference_ci95_high"]) == pytest.approx(1 + half, abs=1e-4)
    assert r1["note"] == r2["note"] == ""


def test_deal_distribution(full):
    (row,) = read(full / "stage2_deal_distribution.csv")
    # Per deal (seat and seed mean): Oracle - B0 = 1, 1, 0.
    assert row["n_deals"] == "3"
    assert [float(row[k]) for k in ("min", "p05", "p25", "p50", "p75", "p95", "max")] == \
        pytest.approx([0, 0.1, 0.5, 1, 1, 1, 1])
    assert float(row["oracle_higher"]) == pytest.approx(2 / 3, abs=1e-4)
    assert float(row["equal"]) == pytest.approx(1 / 3, abs=1e-4)
    assert float(row["oracle_lower"]) == 0


def test_belief_accuracy_table(full):
    rows = read(full / "stage2_belief_accuracy.csv")
    b0 = by(rows, level="B0", source="b0_probe")
    assert float(b0["selfplay_tile_log_likelihood"]) == -1.0 and float(b0["smart_tile_log_likelihood"]) == -1.2
    assert float(b0["smart_minus_selfplay_tile_log_likelihood"]) == pytest.approx(-0.2)
    assert float(b0["smart_minus_selfplay_count_error"]) == pytest.approx(0.2)
    assert {(r["level"], r["source"]) for r in rows} == {
        ("B0", "b0_probe"), ("B1", "b1_baseline"), ("B2", "b2_classifier")}


def test_phase_table_weights_by_decisions_and_joins_belief(full):
    rows = read(full / "stage2_phase.csv")
    cell = by(rows, level="B0", opponent="Smart", min_opponent_tiles="1", situation="floor1", has_one_or_two="yes")
    assert cell["decisions"] == "30" and cell["one_two_legal_decisions"] == "15"
    assert [float(cell[k]) for k in ("pass_rate", "one_two_rate", "one_two_when_legal_rate", "oracle_agreement")] == \
        pytest.approx([0.5, 0.2, 0.4, 0.3])
    assert float(cell["smart_tile_log_likelihood"]) == -2.0 and float(cell["smart_count_error"]) == 0.9
    total = by(rows, level="B0", opponent="Smart", min_opponent_tiles="all", situation="all", has_one_or_two="all")
    # 3 seeds x (10 + 30) decisions; passes only over the 30 non-lead decisions.
    assert total["decisions"] == "120"
    assert float(total["pass_rate"]) == 0.5 and float(total["one_two_rate"]) == pytest.approx(0.05)
    assert float(total["one_two_when_legal_rate"]) == pytest.approx(0.4)
    assert float(total["oracle_agreement"]) == pytest.approx(0.75)
    assert float(total["smart_tile_log_likelihood"]) == pytest.approx(-1.25)
    assert float(total["smart_count_error"]) == pytest.approx((10 * 0.9 + 30 * 0.6) / 40)
    lead = by(rows, level="B0", opponent="Smart", min_opponent_tiles="all", situation="lead", has_one_or_two="all")
    assert lead["pass_rate"] == "" and lead["decisions"] == "90"
    assert not [r for r in rows if r["level"] == "Oracle" and (r["smart_tile_log_likelihood"] or r["smart_count_error"])]


def test_h4_low_tiles_versus_rest(full):
    rows = read(full / "stage2_h4.csv")
    b0 = by(rows, level="B0", opponent="Smart")
    assert (b0["low_decisions"], b0["rest_decisions"]) == ("30", "90")
    assert float(b0["low_oracle_agreement"]) == pytest.approx(0.3)
    assert float(b0["rest_oracle_agreement"]) == pytest.approx(0.9)
    assert float(b0["low_minus_rest"]) == pytest.approx(-0.6)


def test_recovery_is_blank_when_delta_interval_contains_zero(tmp_path):
    results = tmp_path / "results"
    for seed, score in zip((1, 2), (0, 1)):
        write_run(results, "B0", seed, score)
    for seed, score in zip((1, 2), (3, 5)):
        write_run(results, "Oracle", seed, score)
    for seed, score in zip((1, 2), (1, 2)):
        write_run(results, "B1", seed, score)
    aggregate(results, tmp_path / "out")
    rows = read(tmp_path / "out" / "stage2_recovery.csv")
    delta = by(rows, quantity="delta")
    assert float(delta["difference_ci95_low"]) < 0 < float(delta["difference_ci95_high"])
    r1 = by(rows, quantity="R_B1")
    assert r1["estimate"] == "" and r1["note"] == "숨은 정보 가치가 작음 (Δ 구간이 0을 포함)"
    assert r1["difference"] != ""


def test_stage2_runs_without_their_files_are_skipped_with_reasons(tmp_path):
    results = tmp_path / "results"
    write_run(results, "B0", 1, 0, skip=("probe.csv",))
    write_run(results, "B1", 1, 1, skip=("phase.csv",))
    write_run(results, "Oracle", 1, 5)
    _, skipped = aggregate(results, tmp_path / "out")
    assert skipped == ["S2-B0-s2-b0-s1: 2단계 결과 파일 없음 (probe.csv)",
                       "S2-B1-s2-b1-s1: 2단계 결과 파일 없음 (phase.csv)"]
    assert [r["level"] for r in read(tmp_path / "out" / "stage2_ablation.csv")] == ["Oracle"]
    assert read(tmp_path / "out" / "stage2_recovery.csv") == []


def test_two_configs_for_one_level_stop_the_aggregation(tmp_path):
    results = tmp_path / "results"
    write_run(results, "B1", 1, 1)
    write_run(results, "B1", 2, 1, config_name="s2-b1-other")
    with pytest.raises(AggregateError, match="B1"):
        aggregate(results, tmp_path / "out")


def test_stage1_only_results_write_no_stage2_tables_and_clear_old_ones(tmp_path):
    results = tmp_path / "results"
    write_run(results, None, 1, 0.5)
    out = tmp_path / "out"
    out.mkdir()
    (out / "stage2_ablation.csv").write_text("old", encoding="utf-8")
    aggregate(results, out)
    assert not list(out.glob("stage2_*.csv"))
    assert read(out / "summary.csv")


def test_welch_difference_edge_cases():
    assert welch_difference([1.0], [0.0, 1.0]).half_width is None
    same = welch_difference([2.0, 2.0], [1.0, 1.0])
    assert same.estimate == 1 and same.half_width == 0
    # Fractional df rounds down to the more conservative integer t value.
    unequal = welch_difference([0.0, 1.0, 2.0, 3.0], [0.0, 10.0])
    assert 1 < unequal.df < 2 and unequal.half_width == pytest.approx(12.706 * math.sqrt(5 / 12 + 50 / 2))


def test_phase_file_without_current_columns_is_skipped(tmp_path):
    results = tmp_path / "results"
    folder = write_run(results, "Oracle", 1, 5)
    old = [c for c in PHASE_COLUMNS if c not in ("one_two_legal_decisions", "one_two_when_legal_rate")]
    write_csv(folder / "phase.csv", old, [])
    _, skipped = aggregate(results, tmp_path / "out")
    assert skipped == ["S2-Oracle-s2-oracle-s1: 2단계 결과 파일 없음 "
                       "(phase.csv의 열 one_two_legal_decisions, one_two_when_legal_rate)"]


def test_recovery_has_no_interval_note_with_one_seed(tmp_path):
    results = tmp_path / "results"
    write_run(results, "B0", 1, 0)
    write_run(results, "Oracle", 1, 5)
    write_run(results, "B1", 1, 2)
    aggregate(results, tmp_path / "out")
    rows = read(tmp_path / "out" / "stage2_recovery.csv")
    delta = by(rows, quantity="delta")
    assert float(delta["estimate"]) == 5 and delta["difference_ci95_low"] == "" and delta["welch_df"] == ""
    r1 = by(rows, quantity="R_B1")
    assert r1["estimate"] == "" and r1["note"] == "Δ 구간 없음 (시드 1개)" and float(r1["difference"]) == 2


def test_quick_results_are_not_part_of_stage2_tables(tmp_path):
    results = tmp_path / "results"
    write_run(results, "Oracle", 1, 5)
    write_run(results, "B0", 1, 0, quick=True)
    _, skipped = aggregate(results, tmp_path / "out")
    assert skipped == ["S2-B0-s2-b0-s1: 정식 실행 결과가 아님 (evaluator=harness, quick=True)"]
    assert [r["level"] for r in read(tmp_path / "out" / "stage2_ablation.csv")] == ["Oracle"]


def test_stage2_settings_outside_s2_experiments_are_ignored(tmp_path):
    # A SMOKE run with a stage-2 config (even without its stage-2 files) neither blocks nor joins stage 2.
    results = tmp_path / "results"
    write_run(results, "Oracle", 1, 5)
    write_run(results, "B0", 0, 0, experiment="SMOKE", skip=("probe.csv",))
    write_run(results, "Oracle", 0, 9, experiment="SMOKE", config_name="s2-oracle-smoke")
    _, skipped = aggregate(results, tmp_path / "out")
    assert skipped == []
    (row,) = read(tmp_path / "out" / "stage2_ablation.csv")
    assert (row["level"], row["n_seeds"], float(row["main_score"])) == ("Oracle", "1", 5)
    assert {r["experiment"] for r in read(tmp_path / "out" / "summary.csv")} == {"S2-Oracle", "SMOKE"}


def test_b2_reports_its_baseline_too_but_joins_only_its_classifier_by_phase(tmp_path):
    results = tmp_path / "results"
    belief = [belief_row(context, source, ALL, 9, ll, error)
              for source, ll, error in (("b1_baseline", "-2.0", "0.8"), ("b2_classifier", "-1.0", "0.4"))
              for context in ("selfplay", "smart")]
    belief += [belief_row("smart", "b1_baseline", CELL_B, 5, "-3.0", "0.9"),
               belief_row("smart", "b2_classifier", CELL_B, 5, "-0.5", "0.2")]
    write_run(results, "B2", 1, 2, belief=belief)
    aggregate(results, tmp_path / "out")
    accuracy = read(tmp_path / "out" / "stage2_belief_accuracy.csv")
    assert {(r["level"], r["source"]) for r in accuracy} == {("B2", "b1_baseline"), ("B2", "b2_classifier")}
    assert float(by(accuracy, source="b1_baseline")["smart_tile_log_likelihood"]) == -2.0
    assert float(by(accuracy, source="b2_classifier")["smart_count_error"]) == 0.4
    phase = by(read(tmp_path / "out" / "stage2_phase.csv"), level="B2", opponent="Smart",
               min_opponent_tiles="7+", situation="lead", has_one_or_two="no")
    assert (float(phase["smart_tile_log_likelihood"]), float(phase["smart_count_error"])) == (-0.5, 0.2)
