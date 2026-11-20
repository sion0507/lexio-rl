"""체크포인트(학습 중간·최종 상태) 저장 위치.

체크포인트는 용량이 커서 git에 올리지 않는다. 팀원끼리 어디서 주고받을지는 아직 미정이다
(Q-16: 공유 드라이브 / GitHub Release 등). 그래서 저장 위치를 이 파일 하나에 모아 두었다.

지금 동작
- 기본 위치: 저장소의 `checkpoints/<실행 ID>/` (git에 안 올라감)
- 환경 변수 `LEXIO_CHECKPOINT_DIR`을 주면 그 폴더를 씀.
  예를 들어 팀 공유 드라이브(구글 드라이브·OneDrive 동기화 폴더)를 가리키게 하면,
  코드 수정 없이 "공유 드라이브" 방식이 바로 됨.

Q-16이 다른 방식(예: GitHub Release에서 내려받기)으로 정해지면 `CheckpointStore`를 상속한
새 클래스를 만들고 `default_store()`만 바꾸면 된다. 실행기(runner.py)는 이 인터페이스만 쓴다.

폴더 구조
    <위치>/<실행 ID>/latest/   중간 저장 (이어서 돌리기용). progress.json + 학습기가 쓴 파일
    <위치>/<실행 ID>/final/    최종 저장. 이게 있으면 "이 실행은 끝났다"로 보고
                                다른 실행의 선행 조건을 만족한 것으로 봄
"""

import json
import os
import shutil
from pathlib import Path
from typing import Any

CHECKPOINT_ENV = "LEXIO_CHECKPOINT_DIR"
PROGRESS_FILE = "progress.json"


class CheckpointStore:
    """체크포인트를 어디에 두는지 정하는 약속(인터페이스).

    실행기가 쓰는 기능은 아래 네 가지뿐이다.
    - `latest_dir(run_id)`, `final_dir(run_id)`: 학습기가 파일을 쓸/읽을 폴더
    - `has_final(run_id)`: 선행 실행이 끝났는지 확인
    - `commit(run_id, 임시 폴더, kind)`: 다 쓴 임시 폴더를 정식 위치로 옮김
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def run_dir(self, run_id: str) -> Path:
        return self.root / run_id

    def latest_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "latest"

    def final_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "final"

    def has_final(self, run_id: str) -> bool:
        return (self.final_dir(run_id) / PROGRESS_FILE).is_file()

    def staging_dir(self, run_id: str, kind: str) -> Path:
        """저장하는 도중에 컴퓨터가 꺼져도 기존 체크포인트가 망가지지 않도록,
        먼저 임시 폴더에 전부 쓴 뒤 `commit`으로 바꿔치기한다."""
        staging = self.run_dir(run_id) / f"{kind}.saving"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        return staging

    def commit(self, run_id: str, staging: Path, kind: str) -> Path:
        target = self.run_dir(run_id) / kind
        old = self.run_dir(run_id) / f"{kind}.old"
        if old.exists():
            shutil.rmtree(old)
        if target.exists():
            target.rename(old)          # 1) 기존 것을 잠시 옆으로 치우고
        staging.rename(target)          # 2) 새 것을 제자리에 놓은 뒤
        if old.exists():
            shutil.rmtree(old)          # 3) 기존 것을 지운다
        return target

    def read_progress(self, directory: Path) -> dict[str, Any] | None:
        path = directory / PROGRESS_FILE
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def describe(self) -> str:
        """meta.json에 남길 위치 설명."""
        return str(self.root)


def write_progress(directory: Path, progress: dict[str, Any]) -> None:
    (directory / PROGRESS_FILE).write_text(
        json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def default_store(repo_checkpoints: Path) -> CheckpointStore:
    """Q-16이 정해지기 전의 기본 저장소: 환경 변수가 있으면 그 폴더, 없으면 저장소 안 checkpoints/."""
    override = os.environ.get(CHECKPOINT_ENV)
    return CheckpointStore(Path(override) if override else repo_checkpoints)
