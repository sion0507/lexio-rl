"""스펙 3 명령줄: 보기 명령(list, status), 목록 바꾸기(assign, set-status), 실행 목록·설정 파일 검사.

모두 `cli.main([...])`로 사람이 치는 명령과 똑같이 부르고 종료 코드·메시지·파일을 확인한다.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiment_repo import OWNER, install_stub_harness
from lexio_rl.experiments.run_list import load_run_list

SRC = Path(__file__).resolve().parents[1] / "src"


def run_list_text(repo) -> str:
    return (repo.root / "experiments" / "runs.csv").read_text(encoding="utf-8-sig")


# ---------------------------------------------------------------- list / status


def test_list_shows_every_run_with_readiness(repo):
    code, out, _ = repo.cli("list")
    assert code == 0
    assert "A-tiny-s0" in out and "C-tiny-s0" in out
    b_line = next(line for line in out.splitlines() if line.startswith("B-tiny-s0"))
    assert "대기: A-tiny-s0" in b_line
    assert "(6/6개 표시)" in out


def test_list_filters_by_owner_experiment_and_status(repo):
    code, out, _ = repo.cli("list", "--owner", OWNER, "--experiment", "A")
    assert code == 0
    assert "A-tiny-s0" in out and "A-tiny-s1" in out
    assert "B-tiny-s0" not in out and "C-tiny-s0" not in out
    assert "(2/6개 표시)" in out

    repo.cli("set-status", "A-tiny-s1", "실행중")
    code, out, _ = repo.cli("list", "--status", "running")
    assert "A-tiny-s1" in out and "A-tiny-s0" not in out


def test_list_marks_result_complete_from_results_folder(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    assert repo.cli("run", "A-tiny-s0")[0] == 0
    code, out, _ = repo.cli("list")
    a_line = next(line for line in out.splitlines() if line.startswith("A-tiny-s0"))
    assert "완료" in a_line
    b_line = next(line for line in out.splitlines() if line.startswith("B-tiny-s0"))
    assert b_line.rstrip().endswith("예")


def test_status_without_run_id_summarises(repo):
    code, out, _ = repo.cli("status")
    assert code == 0
    assert "전체 6개 실행" in out and "대기 6" in out
    assert f"{OWNER} 5" in out and "(담당 없음) 1" in out


def test_status_with_run_id_shows_details(repo):
    code, out, _ = repo.cli("status", "B-tiny-s0")
    assert code == 0
    assert "실험 B, 설정 tiny, 시드 0" in out
    assert "아직 없음: A-tiny-s0" in out


def test_status_of_unknown_run_is_an_error(repo):
    code, _, err = repo.cli("status", "Z-tiny-s0")
    assert code == 2
    assert "실행 목록에 Z-tiny-s0가 없습니다" in err


def test_view_commands_do_not_change_files(repo):
    before = run_list_text(repo)
    repo.cli("list")
    repo.cli("status")
    repo.cli("status", "A-tiny-s0")
    assert run_list_text(repo) == before
    assert not (repo.root / "results").exists()


# ---------------------------------------------------------------- assign / set-status


def test_assign_writes_owner_and_keeps_bom(repo):
    code, out, _ = repo.cli("assign", "C-tiny-s0", "김철수")
    assert code == 0
    assert "커밋·push" in out
    raw = (repo.root / "experiments" / "runs.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    run = next(r for r in load_run_list(repo.root / "experiments" / "runs.csv") if r.run_id == "C-tiny-s0")
    assert run.owner == "김철수"


def test_assign_rejects_comma_in_name(repo):
    code, _, err = repo.cli("assign", "C-tiny-s0", "김,철수")
    assert code == 2 and "쉼표" in err


@pytest.mark.parametrize("alias,stored", [("실행중", "실행 중"), ("done", "완료"), ("대기", "대기")])
def test_set_status_accepts_aliases(repo, alias, stored):
    code, _, _ = repo.cli("set-status", "A-tiny-s0", alias)
    assert code == 0
    run = next(r for r in load_run_list(repo.root / "experiments" / "runs.csv") if r.run_id == "A-tiny-s0")
    assert run.status == stored


def test_set_status_rejects_unknown_status(repo):
    before = run_list_text(repo)
    code, _, err = repo.cli("set-status", "A-tiny-s0", "끝")
    assert code == 2 and "대기 / 실행중 / 완료" in err
    assert run_list_text(repo) == before


# ---------------------------------------------------------------- 실행 목록·설정 파일 검사


def rows_with(*extra):
    from experiment_repo import RUNS

    return [*RUNS, *extra]


@pytest.mark.parametrize(
    "rows,message",
    [
        (rows_with(("A-tiny-s0", "A", "tiny", 0, OWNER, "")), "두 번 나옵니다"),
        (rows_with(("a-wrong-name", "A", "tiny", 3, OWNER, "")), "<experiment>-<config>-s<seed>"),
        (rows_with(("A-tiny-s-1", "A", "tiny", -1, OWNER, "")), "2**64"),
        (rows_with((f"A-tiny-s{1 << 64}", "A", "tiny", 1 << 64, OWNER, "")), "2**64"),
        (rows_with(("A-tiny-s5", "A", "tiny", 5, OWNER, "Q-tiny-s0")), "목록에 없습니다"),
        (rows_with(("A-nope-s0", "A", "nope", 0, OWNER, "")), "configs/nope.toml"),
    ],
)
def test_bad_run_list_is_rejected_by_every_command(repo, rows, message):
    repo.write_runs(rows)
    for args in (("list",), ("status",), ("run", "A-tiny-s0", "--quick")):
        code, _, err = repo.cli(*args)
        assert code == 2, args
        assert message in err, (args, err)


def test_dependency_cycle_is_rejected(repo):
    repo.write_runs([
        ("A-tiny-s0", "A", "tiny", 0, OWNER, "A-tiny-s1"),
        ("A-tiny-s1", "A", "tiny", 1, OWNER, "A-tiny-s0"),
    ])
    code, _, err = repo.cli("list")
    assert code == 2 and "순환" in err


@pytest.mark.parametrize(
    "config_text,message",
    [
        ('extends = "tiny-base"\ntotla_rounds = 3\n', "모르는 키"),
        ('extends = "tiny-base"\n[evaluation]\nevaluator = "fake"\n', "모르는 키"),
        ('extends = "tiny"\n', "순환"),
        ('extends = "../tiny-base"\n', "쓸 수 없습니다"),
        ('extends = "tiny-base"\nnum_players = 2\n', "num_players"),
        ('extends = "tiny-base"\ntotal_rounds = -1\n', "0 이상"),
    ],
)
def test_bad_config_is_rejected(repo, config_text, message):
    repo.write("configs/tiny.toml", config_text)
    code, _, err = repo.cli("list")
    assert code == 2
    assert message in err, err


def test_missing_value_has_no_code_default(repo):
    repo.write("configs/tiny-base.toml", repo.root.joinpath("configs/tiny-base.toml").read_text(encoding="utf-8").replace("eval_interval = 2\n", ""))
    code, _, err = repo.cli("list")
    assert code == 2
    assert "eval_interval를 적어 주세요 (코드에는 기본값이 없습니다)" in err


def test_missing_quick_value_is_rejected_even_for_official_listing(repo):
    text = repo.root.joinpath("configs/tiny-base.toml").read_text(encoding="utf-8")
    repo.write("configs/tiny-base.toml", text.replace("final_deals = 1\n", ""))
    code, _, err = repo.cli("list")
    assert code == 2 and "[quick]에 final_deals" in err


def test_extends_overrides_tables_key_by_key(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.write("configs/tiny.toml", 'extends = "tiny-base"\ntotal_rounds = 4\n[evaluation]\nopponents = ["Random"]\n')
    repo.commit("tiny 설정 파일 바꿈")
    assert repo.cli("run", "A-tiny-s0")[0] == 0
    from lexio_rl.experiments.results import read_meta

    config = read_meta(repo.result("A-tiny-s0"))["config"]
    assert config["extends_chain"] == ["tiny-base", "tiny"]
    assert config["total_rounds"] == 4
    assert config["evaluation"] == {"opponents": ["Random"], "curve_deals": 1, "final_deals": 2}


def test_module_entry_point_runs_from_a_subfolder(repo):
    """`python -m lexio_rl.experiments`가 저장소 안 아무 폴더에서나 같은 목록을 본다."""
    subfolder = repo.root / "configs"
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONIOENCODING": "utf-8"}
    env.pop("LEXIO_ROOT")      # 루트를 알려 주지 않아도 지금 폴더에서 찾아야 함
    completed = subprocess.run(
        [sys.executable, "-m", "lexio_rl.experiments", "list"], cwd=subfolder, env=env,
        capture_output=True, text=True, encoding="utf-8",
    )
    assert completed.returncode == 0, completed.stderr
    assert "B-tiny-s0" in completed.stdout


def test_view_commands_leave_checkpoint_folders_alone(repo, monkeypatch):
    """다른 창에서 저장 중인 체크포인트(.saving)를 list·status가 지우면 안 된다."""
    saving = repo.checkpoints("A-tiny-s0") / "latest.saving"
    saving.mkdir(parents=True)
    (saving / "half.bin").write_bytes(b"\0")
    old = repo.checkpoints("A-tiny-s0") / "final.old"
    old.mkdir()
    (old / "progress.json").write_text('{"rounds_done": 6, "train_seconds": 0.0}', encoding="utf-8")
    code, out, _ = repo.cli("list")
    b_line = next(line for line in out.splitlines() if line.startswith("B-tiny-s0"))
    assert b_line.rstrip().endswith("예")        # 바꿔치기 도중의 최종 체크포인트도 끝난 것으로 봄
    repo.cli("status", "A-tiny-s0")
    assert (saving / "half.bin").is_file() and old.is_dir()
    assert not (repo.checkpoints("A-tiny-s0") / "final").exists()
