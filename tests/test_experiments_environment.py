"""스펙 3-2: 장치 선택, 시드 고정, 체크포인트 저장 위치."""

import random
from pathlib import Path

import numpy as np
import pytest

from lexio_rl.experiments.checkpoints import CHECKPOINT_ENV, default_store, write_progress
from lexio_rl.experiments.environment_info import (
    git_commit,
    seed_everything,
    select_device,
    system_info,
)


def test_device_defaults_to_an_available_device_and_rejects_missing_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEXIO_DEVICE", raising=False)
    assert select_device() in ("cpu", "cuda", "mps")
    assert select_device("cpu") == "cpu"
    monkeypatch.setenv("LEXIO_DEVICE", "cpu")
    assert select_device() == "cpu"
    monkeypatch.setenv("LEXIO_DEVICE", "tpu")
    with pytest.raises(RuntimeError, match="tpu"):
        select_device()


def test_seed_everything_makes_global_random_repeatable() -> None:
    seed_everything(2**64 - 1)   # 가장 큰 학습 시드도 받아야 함 (평가 하네스 시드 규칙 #9)
    first = (random.random(), np.random.random())
    seed_everything(2**64 - 1)
    assert (random.random(), np.random.random()) == first


def test_environment_info_never_fails(tmp_path: Path) -> None:
    assert git_commit(tmp_path)["commit"] == "unknown"   # git 저장소가 아니어도 멈추지 않음
    assert set(system_info()) == {"os", "python"}


def test_checkpoint_commit_replaces_atomically_and_marks_final(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CHECKPOINT_ENV, raising=False)
    store = default_store(tmp_path / "checkpoints")
    assert store.root == tmp_path / "checkpoints"

    for rounds in (10, 20):
        staging = store.staging_dir("R", "latest")
        (staging / "weights.bin").write_bytes(bytes([rounds]))
        write_progress(staging, {"rounds_done": rounds})
        store.commit("R", staging, "latest")
    assert store.read_progress(store.latest_dir("R")) == {"rounds_done": 20}
    assert sorted(p.name for p in store.run_dir("R").iterdir()) == ["latest"]   # 임시 폴더가 남지 않음

    assert not store.has_final("R")
    staging = store.staging_dir("R", "final")
    write_progress(staging, {"rounds_done": 20})
    store.commit("R", staging, "final")
    assert store.has_final("R")


def test_checkpoint_location_can_point_to_a_shared_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared = tmp_path / "공유 드라이브" / "lexio checkpoints"   # 한글·공백 경로
    monkeypatch.setenv(CHECKPOINT_ENV, str(shared))
    store = default_store(tmp_path / "checkpoints")
    staging = store.staging_dir("R", "final")
    write_progress(staging, {"rounds_done": 1})
    store.commit("R", staging, "final")
    assert (shared / "R" / "final" / "progress.json").is_file()
