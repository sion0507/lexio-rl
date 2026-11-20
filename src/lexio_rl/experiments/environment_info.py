"""장치 자동 선택, 시드 고정, 실행 환경 정보 (05-experiments.md 8절 "경로·장치", meta.json).

PyTorch는 아직 의존성에 없다(D-53). 그래서 PyTorch를 "있으면 쓰고 없으면 넘어가는" 방식으로
불러온다. 스펙 4에서 PyTorch를 넣으면 이 파일을 고치지 않아도 GPU를 자동으로 쓴다.
"""

import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _import_torch() -> Any | None:
    """PyTorch가 설치돼 있으면 모듈을, 아니면 None을 돌려준다."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return torch


def select_device(preferred: str = "auto") -> str:
    """학습에 쓸 장치 이름을 고른다.

    - "auto": NVIDIA GPU(cuda) → Apple GPU(mps) → CPU 순으로 있는 것을 고름
    - "cpu", "cuda", "mps": 그 장치를 강제로 씀 (없으면 오류)
    환경 변수 LEXIO_DEVICE로도 바꿀 수 있다 (예: GPU가 있어도 CPU로 돌려 보고 싶을 때).
    """
    preferred = os.environ.get("LEXIO_DEVICE", preferred)
    torch = _import_torch()
    available = ["cpu"]
    if torch is not None:
        if torch.cuda.is_available():
            available.insert(0, "cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            available.insert(len(available) - 1, "mps")

    if preferred == "auto":
        return available[0]
    if preferred not in available:
        raise RuntimeError(f"장치 {preferred}를 쓸 수 없습니다. 쓸 수 있는 장치: {', '.join(available)}")
    return preferred


def device_description(device: str) -> str:
    """meta.json에 남길 장치 설명. GPU면 그래픽카드 이름, CPU면 프로세서 이름."""
    torch = _import_torch()
    if device == "cuda" and torch is not None:
        return f"cuda ({torch.cuda.get_device_name(0)})"
    if device == "mps":
        return "mps (Apple GPU)"
    return f"cpu ({platform.processor() or platform.machine()})"


def seed_everything(seed: int) -> None:
    """파이썬·NumPy·(있으면) PyTorch의 전역 난수를 한 번에 고정한다.

    학습기는 가능하면 전역 난수 대신 `random.Random(seed)`, `np.random.default_rng(seed)`처럼
    자기 난수 생성기를 따로 만들어 쓰는 것이 좋다. 이 함수는 라이브러리 내부에서 전역 난수를
    쓰는 경우까지 막기 위한 안전장치다.
    NumPy 전역 시드는 2**32 미만만 받으므로 나머지 연산으로 줄인다.
    """
    random.seed(seed)
    np.random.seed(seed % (1 << 32))
    torch = _import_torch()
    if torch is not None:
        torch.manual_seed(seed % (1 << 63))


# 실행기가 실행 중에 스스로 바꾸는 파일. "커밋 안 한 변경" 검사에서 뺀다.
GIT_CHECK_EXCLUDES = ("experiments/runs.csv", "results")


def git_state(root: Path) -> dict[str, Any]:
    """지금 코드의 git commit 해시와 커밋 안 한 변경(새로 만들고 git에 안 넣은 파일 포함) 목록을 돌려준다.

    결과를 어떤 코드로 만들었는지 나중에 추적하기 위해 meta.json에 남기고,
    정식 실행에서는 커밋 안 한 변경이 있으면 실행을 막는 데 쓴다 (D-76).
    실행 목록과 results/는 실행기가 실행 중에 직접 바꾸므로 검사에서 뺀다.
    git이 없거나 저장소가 아니면 commit은 "unknown", dirty_paths는 None이다.
    """

    def run(*args: str) -> str | None:
        try:
            completed = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8",
                timeout=10, check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return completed.stdout

    commit = run("rev-parse", "HEAD")
    excludes = [f":(exclude){path}" for path in GIT_CHECK_EXCLUDES]
    status = run("status", "--porcelain", "--untracked-files=normal", "--", ".", *excludes)
    dirty_paths = None if status is None else [line[3:] for line in status.splitlines() if line.strip()]
    return {"commit": commit.strip() if commit else "unknown", "dirty_paths": dirty_paths}


def package_versions() -> dict[str, str]:
    """결과에 영향을 주는 주요 패키지 버전 (meta.json용). 없는 패키지는 "not installed"."""
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for name in ("lexio-rl", "numpy", "torch"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def system_info() -> dict[str, str]:
    """OS·Python 버전 (meta.json용).

    컴퓨터 이름(호스트 이름)은 개인 정보일 수 있고 git에 올라가므로 넣지 않는다.
    """
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
    }
