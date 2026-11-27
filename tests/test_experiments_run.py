"""스펙 3 `run` 명령: 정식 실행·빠른 확인·안전 검사·이어서 돌리기·체크포인트 복구.

평가는 스펙 2 하네스 대역(experiment_repo.install_stub_harness)이 실제 라운드를 돌려서 한다.
"""

import json
import shutil

from experiment_repo import OWNER, RUNS, git, CrashingTrainer, hide_harness, install_stub_harness
from lexio_rl.experiments.results import missing_result_files, read_curve, read_meta
from lexio_rl.experiments.run_list import load_run_list


def status_of(repo, run_id):
    return next(r for r in load_run_list(repo.root / "experiments" / "runs.csv") if r.run_id == run_id).status


def fake_state(repo, run_id, kind="final"):
    return json.loads((repo.checkpoints(run_id) / kind / "fake_trainer.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 정식 실행


def test_official_run_writes_every_result_file(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    code, out, err = repo.cli("run", "A-tiny-s0")
    assert code == 0, err
    assert "완료" in out
    assert missing_result_files(repo.result("A-tiny-s0")) == []

    meta = read_meta(repo.result("A-tiny-s0"))
    assert meta["status"] == "finished" and meta["finished_at"]
    assert meta["rounds_done"] == 6
    assert meta["run_by"] == OWNER and meta["owner"] == OWNER
    assert meta["evaluator"] == "harness"
    assert len(meta["git"]["commit"]) == 40 and meta["git"]["dirty_paths"] == []
    assert meta["allow_dirty"] is False and meta["ignore_owner"] is False
    assert set(meta["packages"]) == {"lexio-rl", "numpy", "torch"}
    assert meta["resumed"] == []
    assert "host" not in json.dumps(meta).lower()

    curve = read_curve(repo.result("A-tiny-s0"))
    assert sorted({p.rounds for p in curve}) == [0, 2, 4, 6]
    assert {p.opponent for p in curve} == {"Random", "Smart"}
    assert status_of(repo, "A-tiny-s0") == "완료"
    assert (repo.checkpoints("A-tiny-s0") / "final" / "progress.json").is_file()
    assert (repo.root / "runs" / "A-tiny-s0" / "train_log.csv").is_file()


def test_second_run_reports_already_finished(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.cli("run", "A-tiny-s0")
    before = (repo.result("A-tiny-s0") / "meta.json").read_text(encoding="utf-8")
    code, out, _ = repo.cli("run", "A-tiny-s0")
    assert code == 0 and "이미 끝났습니다" in out
    assert (repo.result("A-tiny-s0") / "meta.json").read_text(encoding="utf-8") == before


def test_same_seed_gives_identical_results(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.cli("run", "A-tiny-s0")
    first = {name: (repo.result("A-tiny-s0") / name).read_bytes() for name in ("curve.csv", "eval.csv", "eval_deals.csv.gz")}
    shutil.rmtree(repo.result("A-tiny-s0"))
    shutil.rmtree(repo.checkpoints("A-tiny-s0"))
    assert repo.cli("run", "A-tiny-s0")[0] == 0
    for name, data in first.items():
        assert (repo.result("A-tiny-s0") / name).read_bytes() == data, name


def test_rule_bot_smoke_runs_without_training(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    code, _, err = repo.cli("run", "SMOKE-bot-s0")
    assert code == 0, err
    assert missing_result_files(repo.result("SMOKE-bot-s0")) == []
    curve = read_curve(repo.result("SMOKE-bot-s0"))
    assert [(p.rounds, p.opponent) for p in curve] == [(0, "Random")]
    eval_text = (repo.result("SMOKE-bot-s0") / "eval.csv").read_text(encoding="utf-8")
    assert eval_text.splitlines()[1].startswith("Random,Random,6,")    # 분배 2개 × 좌석 3


def test_official_run_without_harness_refuses_before_training(repo, monkeypatch):
    hide_harness(monkeypatch)
    code, _, err = repo.cli("run", "A-tiny-s0")
    assert code == 2 and "평가 하네스" in err
    assert not repo.result("A-tiny-s0").exists()
    assert not repo.checkpoints("A-tiny-s0").exists()
    assert status_of(repo, "A-tiny-s0") == "대기"


# ---------------------------------------------------------------- 빠른 확인 모드


def test_quick_run_stays_out_of_results_and_run_list(repo, monkeypatch):
    hide_harness(monkeypatch)
    monkeypatch.delenv("LEXIO_OWNER")
    repo.write("configs/tiny.toml", 'extends = "tiny-base"\n# 커밋 안 한 변경\n')
    before = (repo.root / "experiments" / "runs.csv").read_bytes()
    code, out, err = repo.cli("run", "C-tiny-s0", "--quick")    # 담당자 없음·변경 있음이어도 빠른 확인은 됨
    assert code == 0, err
    assert "가짜 평가기" in out
    quick = repo.root / "runs" / "quick" / "C-tiny-s0"
    assert missing_result_files(quick) == []
    meta = read_meta(quick)
    assert meta["evaluator"] == "fake" and meta["config"]["quick"] is True
    assert meta["rounds_done"] == 2
    assert not (repo.root / "results").exists()
    assert not (repo.root / "checkpoints").exists()
    assert (repo.root / "experiments" / "runs.csv").read_bytes() == before


def test_quick_run_uses_harness_when_present(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    assert repo.cli("run", "A-tiny-s0", "--quick")[0] == 0
    assert read_meta(repo.root / "runs" / "quick" / "A-tiny-s0")["evaluator"] == "harness"


# ---------------------------------------------------------------- 정식 실행 안전 검사


def test_owner_must_match(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    monkeypatch.setenv("LEXIO_OWNER", "김철수")
    code, _, err = repo.cli("run", "A-tiny-s0")
    assert code == 2 and "담당자는 이영경" in err and "--ignore-owner" in err
    assert not repo.result("A-tiny-s0").exists()

    code, _, _ = repo.cli("run", "A-tiny-s0", "--ignore-owner")
    assert code == 0
    meta = read_meta(repo.result("A-tiny-s0"))
    assert meta["owner"] == OWNER and meta["run_by"] == "김철수"
    assert meta["ignore_owner"] is True       # 확인을 넘긴 사실이 meta.json에 남음 (D-76)


def test_owner_env_is_required(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    monkeypatch.delenv("LEXIO_OWNER")
    code, _, err = repo.cli("run", "A-tiny-s0")
    assert code == 2 and "LEXIO_OWNER" in err


def test_run_without_owner_is_refused(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    code, _, err = repo.cli("run", "C-tiny-s0", "--ignore-owner")
    assert code == 2 and "담당자가 없습니다" in err and "assign" in err


def test_uncommitted_change_blocks_official_run(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.write("configs/tiny.toml", 'extends = "tiny-base"\ntotal_rounds = 4\n')
    code, _, err = repo.cli("run", "A-tiny-s0")
    assert code == 2 and "configs/tiny.toml" in err and "--allow-dirty" in err
    assert not repo.result("A-tiny-s0").exists()

    code, _, _ = repo.cli("run", "A-tiny-s0", "--allow-dirty")
    assert code == 0
    meta = read_meta(repo.result("A-tiny-s0"))
    assert meta["allow_dirty"] is True
    assert meta["git"]["dirty_paths"] == ["configs/tiny.toml"]
    assert meta["rounds_done"] == 4


def test_new_uncommitted_file_also_blocks(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.write("src/lexio_rl/new_module.py", "x = 1\n")
    code, _, err = repo.cli("run", "A-tiny-s0")
    assert code == 2 and "new_module.py" in err


def test_run_list_and_results_changes_do_not_count_as_dirty(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    assert repo.cli("run", "A-tiny-s0")[0] == 0       # runs.csv와 results/가 바뀐 상태
    code, _, err = repo.cli("run", "A-tiny-s1")
    assert code == 0, err


def test_finished_result_without_checkpoint_is_not_overwritten(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.cli("run", "A-tiny-s0")
    shutil.rmtree(repo.root / "checkpoints")           # 다른 컴퓨터에서 받은 결과인 상황
    before = (repo.result("A-tiny-s0") / "meta.json").read_bytes()
    code, _, err = repo.cli("run", "A-tiny-s0")
    assert code == 2 and "덮어쓰지 않습니다" in err
    assert (repo.result("A-tiny-s0") / "meta.json").read_bytes() == before


def test_fresh_refuses_finished_official_result(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.cli("run", "A-tiny-s0")
    code, _, err = repo.cli("run", "A-tiny-s0", "--fresh")
    assert code == 2 and "--fresh로도 지우지 않습니다" in err
    assert read_meta(repo.result("A-tiny-s0"))["finished_at"]


def test_dependency_must_finish_first(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    code, _, err = repo.cli("run", "B-tiny-s0")
    assert code == 2
    assert "A-tiny-s0 (상태: 대기, 담당: 이영경)" in err
    assert not repo.result("B-tiny-s0").exists()

    assert repo.cli("run", "A-tiny-s0")[0] == 0
    code, _, err = repo.cli("run", "B-tiny-s0")
    assert code == 0, err


# ---------------------------------------------------------------- 이어서 돌리기


def crash_once(repo, at=3):
    CrashingTrainer.crash_at = at
    code, out, _ = repo.cli("run", "CRASH-crash-s0")
    CrashingTrainer.crash_at = None
    return code, out


def test_interrupted_run_resumes_to_the_same_result(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    code, out = crash_once(repo)
    assert code == 130 and "중단됨" in out
    meta = read_meta(repo.result("CRASH-crash-s0"))
    assert meta["status"] == "interrupted" and meta["rounds_done"] == 2
    assert status_of(repo, "CRASH-crash-s0") == "실행 중"

    code, out, err = repo.cli("run", "CRASH-crash-s0")
    assert code == 0, err
    assert "이어서 돌립니다 (2/6 라운드)" in out
    meta = read_meta(repo.result("CRASH-crash-s0"))
    assert meta["status"] == "finished"
    assert [entry["rounds"] for entry in meta["resumed"]] == [2] and meta["resumed"][0]["at"]

    # 한 번에 끝까지 돌린 같은 시드 실행과 학습 상태·학습 곡선이 같아야 한다.
    assert repo.cli("run", "A-tiny-s0")[0] == 0
    assert fake_state(repo, "CRASH-crash-s0") == fake_state(repo, "A-tiny-s0")
    assert (repo.result("CRASH-crash-s0") / "curve.csv").read_bytes() == (repo.result("A-tiny-s0") / "curve.csv").read_bytes()
    log = (repo.root / "runs" / "CRASH-crash-s0" / "train_log.csv").read_text(encoding="utf-8").splitlines()
    assert [line.split(",")[0] for line in log[1:]] == ["2", "4", "6"]


def test_crash_while_swapping_checkpoint_keeps_previous_one(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    crash_once(repo)
    run_dir = repo.checkpoints("CRASH-crash-s0")
    (run_dir / "latest").rename(run_dir / "latest.old")          # 2단계와 3단계 사이에서 꺼진 상황
    (run_dir / "latest.saving").mkdir()
    (run_dir / "latest.saving" / "half.bin").write_bytes(b"\0")    # 반쯤 쓰다 만 새 체크포인트

    code, out, _ = repo.cli("status", "CRASH-crash-s0")
    assert "중간 체크포인트: 2라운드" in out

    code, out, err = repo.cli("run", "CRASH-crash-s0")
    assert code == 0, err
    assert "이어서 돌립니다 (2/6 라운드)" in out
    assert not (run_dir / "latest.old").exists() and not (run_dir / "latest.saving").exists()


def test_final_checkpoint_without_finish_record_is_completed(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.cli("run", "A-tiny-s0")
    result = repo.result("A-tiny-s0")
    meta = read_meta(result)
    meta.update(finished_at=None, status="running")                # 완료 기록 직전에 꺼진 상황
    (result / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (result / "eval.csv").unlink()
    repo.cli("set-status", "A-tiny-s0", "실행중")

    code, out, err = repo.cli("run", "A-tiny-s0")
    assert code == 0, err
    assert "마무리만" in out
    meta = read_meta(result)
    assert meta["finished_at"] and meta["rounds_done"] == 6
    assert meta["resumed"][-1]["finalize_only"] is True
    assert missing_result_files(result) == []
    assert status_of(repo, "A-tiny-s0") == "완료"


def test_finalize_with_all_files_does_not_build_the_trainer(repo, monkeypatch):
    """Stage-1 path (no final-evaluation hook files): nothing to redo, so no trainer is built."""
    from lexio_rl.experiments.fake import FakeTrainer
    from lexio_rl.experiments.registry import TRAINERS

    install_stub_harness(monkeypatch)
    repo.cli("run", "A-tiny-s0")
    result = repo.result("A-tiny-s0")
    meta = read_meta(result)
    meta.update(finished_at=None, status="running")
    (result / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    built = []

    class Counting(FakeTrainer):
        def __init__(self, context):
            built.append(context.run_id)
            super().__init__(context)

    monkeypatch.setitem(TRAINERS, "fake", Counting)
    code, out, err = repo.cli("run", "A-tiny-s0")
    assert code == 0, err
    assert "마무리만" in out and built == []
    assert read_meta(result)["finished_at"]


def test_final_checkpoint_without_curve_is_refused(repo, monkeypatch):
    """curve.csv는 최종 체크포인트보다 먼저 쓰이므로, 없으면 빈 곡선으로 채워 완료 처리하지 않는다."""
    install_stub_harness(monkeypatch)
    repo.cli("run", "A-tiny-s0")
    result = repo.result("A-tiny-s0")
    meta = read_meta(result)
    meta.update(finished_at=None, status="running")
    (result / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (result / "curve.csv").unlink()

    code, _, err = repo.cli("run", "A-tiny-s0")
    assert code == 2 and "curve.csv" in err and "--fresh" in err
    assert not (result / "curve.csv").exists()
    assert read_meta(result)["finished_at"] is None


def test_progress_without_checkpoint_is_refused(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    crash_once(repo)
    shutil.rmtree(repo.root / "checkpoints")
    code, _, err = repo.cli("run", "CRASH-crash-s0")
    assert code == 2 and "이어서 돌릴 체크포인트가 없습니다" in err and "--fresh" in err


def test_fresh_sets_unfinished_result_aside(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    crash_once(repo)
    code, out, err = repo.cli("run", "CRASH-crash-s0", "--fresh")
    assert code == 0, err
    assert "옮겨 두고 처음부터" in out
    backups = list((repo.root / "runs" / "CRASH-crash-s0" / "replaced").iterdir())
    assert len(backups) == 1 and (backups[0] / "meta.json").is_file()
    meta = read_meta(repo.result("CRASH-crash-s0"))
    assert meta["resumed"] == [] and meta["status"] == "finished"


def test_uncommitted_owner_change_does_not_pass_owner_check(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    monkeypatch.setenv("LEXIO_OWNER", "김철수")
    assert repo.cli("assign", "A-tiny-s0", "김철수")[0] == 0      # 커밋하지 않고 담당만 바꿈
    code, _, err = repo.cli("run", "A-tiny-s0")
    assert code == 2 and "experiments/runs.csv (A-tiny-s0 줄)" in err

    repo.commit("담당 넘겨받음")
    code, _, err = repo.cli("run", "A-tiny-s0")
    assert code == 0, err
    assert read_meta(repo.result("A-tiny-s0"))["git"]["dirty_paths"] == []


def test_uncommitted_seed_change_is_refused(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.write_runs([*RUNS, ("A-tiny-s7", "A", "tiny", 7, OWNER, "")])     # 커밋 안 한 새 줄
    code, _, err = repo.cli("run", "A-tiny-s7")
    assert code == 2 and "A-tiny-s7 줄" in err


def test_status_change_alone_is_not_dirty(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.cli("set-status", "A-tiny-s0", "실행중")
    code, _, err = repo.cli("run", "A-tiny-s0")
    assert code == 0, err


def test_korean_file_name_is_recorded_readably(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.write("configs/메모 (임시).toml", "")
    code, _, _ = repo.cli("run", "A-tiny-s0", "--allow-dirty")
    assert code == 0
    assert read_meta(repo.result("A-tiny-s0"))["git"]["dirty_paths"] == ["configs/메모 (임시).toml"]


def test_renamed_file_lists_new_name_only(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.write("src/lexio_rl/old.py", "x = 1\n")
    repo.commit("파일 추가")
    git(repo.root, "mv", "src/lexio_rl/old.py", "src/lexio_rl/새 이름.py")
    assert repo.cli("run", "A-tiny-s0", "--allow-dirty")[0] == 0
    assert read_meta(repo.result("A-tiny-s0"))["git"]["dirty_paths"] == ["src/lexio_rl/새 이름.py"]


def test_relative_checkpoint_dir_is_under_repo_root(repo, monkeypatch, tmp_path):
    install_stub_harness(monkeypatch)
    monkeypatch.setenv("LEXIO_CHECKPOINT_DIR", "공유 체크포인트")
    monkeypatch.chdir(tmp_path)
    assert repo.cli("run", "A-tiny-s0")[0] == 0
    assert (repo.root / "공유 체크포인트" / "A-tiny-s0" / "final" / "progress.json").is_file()
    assert not (tmp_path / "공유 체크포인트").exists()


def test_refused_run_does_not_touch_checkpoints(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    crash_once(repo)
    run_dir = repo.checkpoints("CRASH-crash-s0")
    (run_dir / "latest.saving").mkdir()
    monkeypatch.setenv("LEXIO_OWNER", "김철수")
    code, _, _ = repo.cli("run", "CRASH-crash-s0")              # 담당자 확인에서 거부됨
    assert code == 2
    assert (run_dir / "latest.saving").is_dir()


def test_rerun_of_finished_run_repairs_run_list_status(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.cli("run", "A-tiny-s0")
    repo.cli("set-status", "A-tiny-s0", "실행중")                # 완료 기록 직후 목록만 못 바꾼 상황
    code, out, _ = repo.cli("run", "A-tiny-s0")
    assert code == 0 and "이미 끝났습니다" in out
    assert status_of(repo, "A-tiny-s0") == "완료"


def test_dependency_final_left_as_old_is_restored_before_use(repo, monkeypatch):
    install_stub_harness(monkeypatch)
    repo.cli("run", "A-tiny-s0")
    run_dir = repo.checkpoints("A-tiny-s0")
    (run_dir / "final").rename(run_dir / "final.old")              # 선행 실행이 바꿔치기 도중 꺼진 상황
    code, _, err = repo.cli("run", "B-tiny-s0")
    assert code == 0, err
    assert (run_dir / "final" / "progress.json").is_file() and not (run_dir / "final.old").exists()
