"""스펙 3 부품 단위 테스트: 장치 선택, 상세 로그, 체크포인트 저장, 실제 평가 하네스 연결."""

import csv
import gzip
import io

import pytest

from lexio_rl.experiments.checkpoints import CheckpointStore
from lexio_rl.experiments.environment_info import select_device, system_info
from lexio_rl.experiments.recorder import CsvRecorder


def test_device_selection(monkeypatch):
    monkeypatch.delenv("LEXIO_DEVICE", raising=False)
    assert select_device("cpu") == "cpu"
    assert select_device() in ("cuda", "mps", "cpu")
    monkeypatch.setenv("LEXIO_DEVICE", "cpu")
    assert select_device() == "cpu"


def test_unavailable_device_is_an_error(monkeypatch):
    monkeypatch.setattr("lexio_rl.experiments.environment_info._import_torch", lambda: None)
    monkeypatch.delenv("LEXIO_DEVICE", raising=False)
    with pytest.raises(RuntimeError, match="cuda"):
        select_device("cuda")


def test_system_info_has_no_machine_name():
    assert set(system_info()) == {"os", "python"}


def test_recorder_truncates_rows_after_checkpoint(tmp_path):
    recorder = CsvRecorder(tmp_path)
    for rounds in (10, 20, 30):
        recorder.log(rounds, {"loss": rounds / 10, "bad": float("nan")})
    recorder.close()
    recorder = CsvRecorder(tmp_path, truncate_after=20)
    recorder.log(30, {"loss": 9.0})
    recorder.close()
    lines = (tmp_path / "train_log.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "rounds,key,value"
    assert [line.split(",")[0] for line in lines[1:]] == ["10", "10", "20", "20", "30"]
    assert "10,bad,nan" in lines


def test_checkpoint_save_replaces_and_failed_write_keeps_old(tmp_path):
    store = CheckpointStore(tmp_path / "체크포인트 (공유)")
    store.save("R", "latest", lambda d: (d / "w.txt").write_text("1"), {"rounds_done": 1, "train_seconds": 0.0})
    store.save("R", "latest", lambda d: (d / "w.txt").write_text("2"), {"rounds_done": 2, "train_seconds": 0.0})
    assert (store.latest_dir("R") / "w.txt").read_text() == "2"

    def broken(directory):
        (directory / "w.txt").write_text("반쯤")
        raise OSError("디스크 가득 참")

    with pytest.raises(OSError):
        store.save("R", "latest", broken, {"rounds_done": 3, "train_seconds": 0.0})
    assert store.read_progress("R", "latest")["rounds_done"] == 2
    assert not store.has_final("R")


def test_recover_after_swap_finished_drops_old(tmp_path):
    store = CheckpointStore(tmp_path)
    store.save("R", "final", lambda d: None, {"rounds_done": 5, "train_seconds": 1.0})
    (store.run_dir("R") / "final.old").mkdir()        # 3단계와 4단계 사이에서 꺼진 상황
    assert store.recover("R") == []
    assert store.has_final("R") and not (store.run_dir("R") / "final.old").exists()


def without_timing(path):
    """CSV(또는 .csv.gz)를 읽어 마지막 열(결정 시간)을 뺀 줄 목록으로."""
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return [row[:-1] for row in csv.reader(io.StringIO(raw.decode("utf-8")))]


def test_real_harness_through_adapter(tmp_path):
    """실제 하네스(#9)로 같은 입력 → 같은 파일인지 확인한다."""
    from lexio_rl.experiments.evaluation_adapter import HarnessEvaluator
    from lexio_rl.experiments.registry import resolve_opponent

    evaluator = HarnessEvaluator()
    outputs = []
    for name in ("a", "b"):
        summaries = evaluator.evaluate(resolve_opponent("Random"), ["Random"], tmp_path / name, num_players=3, num_deals=2)
        assert summaries[0].rounds == 6
        outputs.append((without_timing(tmp_path / name / "eval.csv"), without_timing(tmp_path / name / "eval_deals.csv.gz")))
    assert outputs[0] == outputs[1]     # 결정 시간(마지막 열)만 컴퓨터 속도에 따라 다름


def test_concurrent_status_updates_keep_every_change(tmp_path):
    """Several runs on one machine set their status at once (stage-2 parallel runs, #48)."""
    from concurrent.futures import ThreadPoolExecutor

    from lexio_rl.experiments.run_list import COLUMNS, load_run_list, set_status

    path = tmp_path / "runs.csv"
    ids = [f"FAKE-fake-smoke-s{seed}" for seed in range(12)]
    path.write_text(",".join(COLUMNS) + "\n" + "".join(
        f"{run_id},FAKE,fake-smoke,{seed},,대기,,\n" for seed, run_id in enumerate(ids)), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda run_id: set_status(path, run_id, "실행 중"), ids))
    assert {run.status for run in load_run_list(path)} == {"실행 중"}
    assert not path.with_name("runs.csv.lock").exists()
