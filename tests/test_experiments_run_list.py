"""스펙 3-1: 실행 목록과 설정 파일 읽기."""

from pathlib import Path

import pytest

from lexio_rl.experiments.config import ConfigError, load_config, parse_config
from lexio_rl.experiments.paths import RepoPaths
from lexio_rl.experiments.run_list import (
    STATUS_DONE,
    STATUS_RUNNING,
    RunListError,
    find_run,
    load_run_list,
    set_status,
)

HEADER = "run_id,experiment,config,seed,owner,status,depends_on,note\n"


def write_list(path: Path, body: str, *, bom: bool = True) -> Path:
    path.write_text(HEADER + body, encoding="utf-8-sig" if bom else "utf-8")
    return path


def test_run_list_reads_rows_with_or_without_bom(tmp_path: Path) -> None:
    for bom in (True, False):
        path = write_list(
            tmp_path / f"runs-{bom}.csv",
            "A-s0,A,cfg,0,이영경,대기,,메모\nB-s1,B,cfg,1,,,A-s0;  ,\n\n",
            bom=bom,
        )
        runs = load_run_list(path)
        assert [run.run_id for run in runs] == ["A-s0", "B-s1"]
        assert runs[0].owner == "이영경" and runs[0].note == "메모"
        assert runs[1].status == "대기"            # 빈칸이면 대기
        assert runs[1].depends_on == ("A-s0",)      # 빈 조각은 무시


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("A,A,cfg,0,,,,\nA,A,cfg,1,,,,\n", "두 번"),
        ("A,A,cfg,0,,,X,\n", "목록에 없습니다"),
        ("A,A,cfg,0,,,B,\nB,B,cfg,0,,,A,\n", "순환"),
        ("A,A,cfg,-1,,,,\n", "미만"),
        (f"A,A,cfg,{2**64},,,,\n", "미만"),
        ("A,A,cfg,x,,,,\n", "정수"),
        ("A,A,cfg,0,,끝남,,\n", "status"),
        ("a b,A,cfg,0,,,,\n", "실행 ID"),
        ("A,,cfg,0,,,,\n", "experiment"),
    ],
)
def test_run_list_rejects_mistakes_with_a_helpful_message(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(RunListError, match=message):
        load_run_list(write_list(tmp_path / "runs.csv", body))


def test_set_status_updates_only_that_row_and_keeps_bom(tmp_path: Path) -> None:
    path = write_list(tmp_path / "runs.csv", "A,A,cfg,0,,,,\nB,B,cfg,0,,,A,\n")
    set_status(path, "A", STATUS_RUNNING, owner="이영경")
    set_status(path, "A", STATUS_DONE)
    runs = load_run_list(path)
    assert find_run(runs, "A").status == STATUS_DONE
    assert find_run(runs, "A").owner == "이영경"   # owner를 안 넘기면 그대로
    assert find_run(runs, "B").status == "대기"
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with pytest.raises(KeyError):
        set_status(path, "Z", STATUS_DONE)


def test_repository_run_list_and_sample_config_are_valid() -> None:
    paths = RepoPaths.discover()
    runs = load_run_list(paths.run_list)
    for run in runs:
        load_config(paths.configs, run.config)
        load_config(paths.configs, run.config, quick=True)


def test_config_quick_mode_overrides_only_the_size(tmp_path: Path) -> None:
    (tmp_path / "c.toml").write_text(
        'trainer = "fake"\ntotal_rounds = 1000\neval_interval = 100\n'
        '[evaluation]\nopponents = ["Random"]\ncurve_deals = 50\nfinal_deals = 3334\n'
        "[trainer_options]\nlr = 0.1\n[quick]\ntotal_rounds = 6\n",
        encoding="utf-8",
    )
    normal = load_config(tmp_path, "c")
    quick = load_config(tmp_path, "c", quick=True)
    assert (normal.total_rounds, normal.eval_interval, normal.evaluation.final_deals) == (1000, 100, 3334)
    assert (quick.total_rounds, quick.eval_interval, quick.evaluation.final_deals) == (6, 10, 1)
    assert quick.trainer_options == normal.trainer_options == {"lr": 0.1}
    assert quick.to_dict()["quick"] is True


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({}, "trainer"),
        ({"trainer": "fake", "total_rounds": 0}, "total_rounds"),
        ({"trainer": "fake", "total_rounds": 5, "num_players": 2}, "num_players"),
        ({"trainer": "fake", "total_rounds": 5, "evaluation": {"opponents": []}}, "opponents"),
        ({"trainer": "fake", "total_rounds": 5, "evaluation": {"opponents": ["R", "R"]}}, "두 번"),
        ({"trainer": "fake", "total_rounds": 5, "evaluation": {"evaluator": "x"}}, "evaluator"),
    ],
)
def test_config_rejects_mistakes(data: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_config("c", data)


def test_missing_config_names_the_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nothing.toml"):
        load_config(tmp_path, "nothing")
