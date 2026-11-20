"""스펙 3-5: 진입점. 가짜 학습기를 넣은 빠른 확인 모드로 실행 ID 하나를 끝까지 돌려 본다."""

import csv
import gzip
import json
import shutil
from pathlib import Path

import pytest

from lexio_rl.experiments.checkpoints import CheckpointStore
from lexio_rl.experiments.fake import FakeEvaluator
from lexio_rl.experiments.paths import RepoPaths
from lexio_rl.experiments.results import CURVE_COLUMNS, missing_result_files, read_curve, read_meta
from lexio_rl.experiments.run_list import find_run, load_run_list
from lexio_rl.experiments.runner import DependencyMissingError, run_experiment

CONFIG = """
trainer = "fake"
total_rounds = 6
eval_interval = 2
[evaluation]
opponents = ["Random", "Smart"]
curve_deals = 1
final_deals = 2
evaluator = "fake"
[trainer_options]
{options}
[quick]
total_rounds = 2
eval_interval = 1
"""


def make_repo(tmp_path: Path, options: str = "") -> RepoPaths:
    """임시 폴더에 저장소 모양(pyproject.toml, src/lexio_rl, 실행 목록, 설정)을 만든다.
    폴더 이름에 한글·공백을 넣어 Windows 바탕 화면 같은 경로에서도 도는지 함께 확인한다."""
    root = tmp_path / "바탕 화면" / "lexio rl"
    (root / "src" / "lexio_rl").mkdir(parents=True)
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (root / "configs").mkdir()
    (root / "configs" / "tiny.toml").write_text(CONFIG.format(options=options), encoding="utf-8")
    (root / "experiments").mkdir()
    (root / "experiments" / "runs.csv").write_text(
        "run_id,experiment,config,seed,owner,status,depends_on,note\n"
        "A-s0,A,tiny,0,이영경,대기,,\n"
        "A-s1,A,tiny,1,,대기,,\n"
        "B-s0,B,tiny,0,,대기,A-s0,\n",
        encoding="utf-8-sig",
    )
    return RepoPaths(root)


def test_full_run_writes_every_result_file_and_marks_done(tmp_path: Path) -> None:
    paths = make_repo(tmp_path)
    store = CheckpointStore(paths.checkpoints)
    outcome = run_experiment("A-s0", paths=paths, store=store, evaluator=FakeEvaluator())

    result = paths.results / "A-s0"
    assert outcome.result_dir == result and outcome.rounds_done == 6
    assert missing_result_files(result) == []

    meta = read_meta(result)
    assert meta["status"] == "finished" and meta["finished_at"]
    assert (meta["run_id"], meta["experiment"], meta["seed"], meta["owner"]) == ("A-s0", "A", 0, "이영경")
    assert meta["config"]["total_rounds"] == 6 and meta["device"]
    assert {"git", "os", "python", "started_at", "total_train_seconds"} <= set(meta)

    curve = read_curve(result)
    # 0, 2, 4, 6라운드 × 상대 2명
    assert [(p.rounds, p.opponent) for p in curve] == [
        (r, o) for r in (0, 2, 4, 6) for o in ("Random", "Smart")
    ]
    with (result / "curve.csv").open(encoding="utf-8") as file:
        assert tuple(next(csv.reader(file))) == CURVE_COLUMNS
    with gzip.open(result / "eval_deals.csv.gz", "rt", encoding="utf-8") as file:
        assert len(list(csv.reader(file))) == 1 + 2 * 2 * 3   # 상대 2 × 분배 2 × 좌석 3

    assert store.has_final("A-s0")
    assert (paths.runs / "A-s0" / "train_log.csv").is_file()        # 상세 로그는 runs/
    assert find_run(load_run_list(paths.run_list), "A-s0").status == "완료"

    # 이미 끝난 실행은 다시 돌리지 않는다
    again = run_experiment("A-s0", paths=paths, store=store, evaluator=FakeEvaluator())
    assert again.already_finished


def test_quick_mode_keeps_results_out_of_results_folder(tmp_path: Path) -> None:
    paths = make_repo(tmp_path)
    outcome = run_experiment("A-s1", quick=True, paths=paths)
    assert outcome.result_dir == paths.runs / "quick" / "A-s1"
    assert missing_result_files(outcome.result_dir) == []
    assert read_meta(outcome.result_dir)["config"]["quick"] is True
    assert not (paths.results / "A-s1").exists()
    assert not paths.checkpoints.exists()                                   # 가짜 체크포인트가 본 위치에 안 생김
    assert find_run(load_run_list(paths.run_list), "A-s1").status == "대기"  # 상태도 안 바꿈


def test_missing_dependency_stops_before_training_and_says_what_is_needed(tmp_path: Path) -> None:
    paths = make_repo(tmp_path)
    store = CheckpointStore(paths.checkpoints)
    with pytest.raises(DependencyMissingError, match="A-s0") as error:
        run_experiment("B-s0", paths=paths, store=store, evaluator=FakeEvaluator())
    assert "이영경" in str(error.value)        # 누구에게 받으면 되는지
    assert not (paths.results / "B-s0").exists()

    run_experiment("A-s0", paths=paths, store=store, evaluator=FakeEvaluator())
    run_experiment("B-s0", paths=paths, store=store, evaluator=FakeEvaluator())
    assert store.has_final("B-s0")


def test_interrupted_run_resumes_from_the_last_checkpoint(tmp_path: Path) -> None:
    paths = make_repo(tmp_path, options="crash_after_rounds = 3")
    store = CheckpointStore(paths.checkpoints)
    with pytest.raises(KeyboardInterrupt):
        run_experiment("A-s0", paths=paths, store=store, evaluator=FakeEvaluator())
    assert read_meta(paths.results / "A-s0")["status"] == "interrupted"
    assert store.read_progress(store.latest_dir("A-s0"))["rounds_done"] == 2

    # "컴퓨터를 다시 켜서" 멈추는 옵션을 빼고 같은 명령으로 다시 실행
    (paths.configs / "tiny.toml").write_text(CONFIG.format(options=""), encoding="utf-8")
    run_experiment("A-s0", paths=paths, store=store, evaluator=FakeEvaluator())
    meta = read_meta(paths.results / "A-s0")
    assert meta["status"] == "finished" and meta["resumed_from_rounds"] == [2]
    assert [p.rounds for p in read_curve(paths.results / "A-s0")][::2] == [0, 2, 4, 6]

    # 이어서 돌린 결과는 중단 없이 돌린 결과와 같아야 한다 (가짜 학습기의 난수 상태까지 비교)
    resumed_state = json.loads((store.final_dir("A-s0") / "fake_trainer.json").read_text(encoding="utf-8"))
    shutil.rmtree(paths.root)
    paths = make_repo(tmp_path)
    store = CheckpointStore(paths.checkpoints)
    run_experiment("A-s0", paths=paths, store=store, evaluator=FakeEvaluator())
    straight_state = json.loads((store.final_dir("A-s0") / "fake_trainer.json").read_text(encoding="utf-8"))
    assert resumed_state == straight_state


def test_fresh_starts_over(tmp_path: Path) -> None:
    paths = make_repo(tmp_path)
    store = CheckpointStore(paths.checkpoints)
    run_experiment("A-s0", paths=paths, store=store, evaluator=FakeEvaluator())
    outcome = run_experiment("A-s0", fresh=True, paths=paths, store=store, evaluator=FakeEvaluator())
    assert not outcome.already_finished
    assert read_meta(paths.results / "A-s0")["resumed_from_rounds"] == []


def test_unknown_run_id_is_reported(tmp_path: Path) -> None:
    paths = make_repo(tmp_path)
    with pytest.raises(KeyError, match="Z"):
        run_experiment("Z", paths=paths)
