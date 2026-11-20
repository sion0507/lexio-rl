"""체크포인트(학습 중간·최종 상태) 저장과 복구 (D-66, D-77).

체크포인트는 용량이 커서 git에 올리지 않는다. 위치는 `RepoPaths.checkpoint_root()`가 정한다
(기본 `checkpoints/`, 환경 변수 `LEXIO_CHECKPOINT_DIR`로 공유 폴더 지정 가능, Q-16).

폴더 구조
    <위치>/<실행 ID>/latest/   중간 저장 (이어서 돌리기용). progress.json + 학습기가 쓴 파일
    <위치>/<실행 ID>/final/    최종 저장. 이게 있으면 "이 실행은 끝났다"로 보고
                                다른 실행의 선행 조건을 만족한 것으로 봄

안전하게 바꿔치기하는 순서 (`commit`)
    1. 새 체크포인트를 `<종류>.saving/`에 전부 쓴다
    2. 기존 `<종류>/`를 `<종류>.old/`로 옮긴다
    3. `<종류>.saving/`을 `<종류>/`로 옮긴다
    4. `<종류>.old/`를 지운다
어느 단계에서 컴퓨터가 꺼져도 `recover`가 다음 실행 때 상태를 바로잡는다.
    - 2와 3 사이에서 꺼짐 → `<종류>/`가 없고 `.old`만 있음 → `.old`를 되돌려 놓음 (옛 체크포인트로 이어서)
    - 3과 4 사이에서 꺼짐 → 둘 다 있음 → 새 것이 완성됐으므로 `.old`만 지움
    - 1 도중에 꺼짐 → `.saving`이 반쯤 쓰여 있음 → 버림
"""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

PROGRESS_FILE = "progress.json"
KINDS = ("latest", "final")


class CheckpointStore:
    """체크포인트를 어디에 어떻게 두는지 정하는 곳. 실행기는 이 클래스만 쓴다.

    Q-16이 "공유 드라이브"가 아닌 다른 방식(예: GitHub Release에서 내려받기)으로 정해지면
    이 클래스를 상속해 `has_final`과 `final_dir`만 바꾸면 된다.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def run_dir(self, run_id: str) -> Path:
        return self.root / run_id

    def _dir(self, run_id: str, kind: str, suffix: str = "") -> Path:
        return self.run_dir(run_id) / f"{kind}{suffix}"

    def latest_dir(self, run_id: str) -> Path:
        return self._dir(run_id, "latest")

    def final_dir(self, run_id: str) -> Path:
        return self._dir(run_id, "final")

    def recover(self, run_id: str) -> list[str]:
        """저장 도중 꺼진 흔적을 정리하고, 무엇을 했는지 설명 목록을 돌려준다.
        실행기(`run`)만 부른다. 같은 실행을 두 창에서 동시에 돌리지 않는다는 전제다 (담당자 확인, D-76)."""
        notes = []
        for kind in KINDS:
            target, old, saving = (self._dir(run_id, kind, s) for s in ("", ".old", ".saving"))
            if saving.exists():
                shutil.rmtree(saving)
                notes.append(f"{kind}: 저장 도중 멈춘 미완성 체크포인트를 버렸습니다")
            if old.exists():
                if target.exists():
                    shutil.rmtree(old)
                else:
                    old.rename(target)
                    notes.append(f"{kind}: 바꿔치기 도중 멈춰서 직전 체크포인트를 되돌려 놓았습니다")
        return notes

    def read_progress(self, run_id: str, kind: str) -> dict[str, Any] | None:
        """그 종류의 체크포인트가 몇 라운드까지 했는지(progress.json)를 읽는다. 없으면 None.

        파일을 바꾸지 않는다 (`list`·`status`도 쓰므로, 다른 창에서 저장 중인 `.saving`을 건드리면 안 됨).
        바꿔치기 도중 멈춰 `.old`만 남은 경우에는 `recover`가 되돌려 놓을 그 체크포인트를 읽는다.
        """
        for directory in (self._dir(run_id, kind), self._dir(run_id, kind, ".old")):
            path = directory / PROGRESS_FILE
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
        return None

    def has_final(self, run_id: str) -> bool:
        return self.read_progress(run_id, "final") is not None

    def save(self, run_id: str, kind: str, write: Callable[[Path], None], progress: dict[str, Any]) -> Path:
        """`write(폴더)`로 학습기가 파일을 쓰게 하고, progress.json을 더한 뒤 안전하게 바꿔치기한다."""
        if kind not in KINDS:
            raise ValueError(f"체크포인트 종류는 {KINDS} 중 하나여야 합니다: {kind}")
        self.recover(run_id)
        target, old, saving = (self._dir(run_id, kind, s) for s in ("", ".old", ".saving"))
        saving.mkdir(parents=True)
        write(saving)
        (saving / PROGRESS_FILE).write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        if target.exists():
            target.rename(old)      # 2) 기존 것을 옆으로
        saving.rename(target)       # 3) 새 것을 제자리에
        if old.exists():
            shutil.rmtree(old)      # 4) 기존 것을 지움
        return target

    def discard(self, run_id: str) -> None:
        """그 실행의 체크포인트를 모두 버린다 (`--fresh`에서만 사용)."""
        if self.run_dir(run_id).exists():
            shutil.rmtree(self.run_dir(run_id))

    def describe(self) -> str:
        """meta.json에 남길 위치 설명."""
        return str(self.root)
