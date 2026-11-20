"""Spec 2 compatibility tests; the merged Spec 3 implementation is unchanged."""

import csv
import gzip
from pathlib import Path

from lexio_rl.agents import SmartAgent
from lexio_rl.experiments.evaluation_adapter import HarnessEvaluator
from lexio_rl.experiments.paths import RepoPaths
from lexio_rl.experiments.registry import resolve_opponent
from lexio_rl.experiments.results import missing_result_files, read_meta
from lexio_rl.experiments.runner import run_experiment


def test_existing_registry_resolves_production_smart():
    factory = resolve_opponent("Smart")
    assert factory is SmartAgent
    assert factory().variant == "D" and factory().name == "Smart"


def test_main_runner_smoke_uses_real_harness_and_production_smart(tmp_path: Path):
    (tmp_path / "src/lexio_rl").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "configs").mkdir()
    (tmp_path / "experiments").mkdir()
    (tmp_path / "configs/tiny.toml").write_text(
        'trainer = "fake"\ntotal_rounds = 2\neval_interval = 1\n'
        '[evaluation]\nopponents = ["Random", "Greedy", "Smart"]\n'
        'curve_deals = 1\nfinal_deals = 2\nevaluator = "harness"\n', encoding="utf-8"
    )
    (tmp_path / "experiments/runs.csv").write_text(
        "run_id,experiment,config,seed,owner,status,depends_on,note\n"
        "SMART-smoke,SMART,tiny,0,,대기,,\n", encoding="utf-8-sig"
    )
    outcome = run_experiment("SMART-smoke", paths=RepoPaths(tmp_path), evaluator=HarnessEvaluator())
    assert outcome.rounds_done == 2
    assert missing_result_files(outcome.result_dir) == []
    assert read_meta(outcome.result_dir)["status"] == "finished"
    with (outcome.result_dir / "eval.csv").open(encoding="utf-8", newline="") as source:
        assert [row["opponent"] for row in csv.DictReader(source)] == ["Random", "Greedy", "Smart"]
    with gzip.open(outcome.result_dir / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as source:
        assert len(list(csv.DictReader(source))) == 18
