"""저장소 안의 폴더 위치를 한곳에서 정한다 (05-experiments.md 8절 "경로·장치" 규칙).

규칙
- 절대 경로를 코드에 쓰지 않는다. 모든 경로는 "저장소 루트" 기준으로 만든다.
- 사용자가 명령줄에 상대 경로를 주면(예: `aggregate --out 표`) 명령을 친 폴더가 아니라
  저장소 루트 기준으로 해석한다 (`resolve_user_path`).
- `pathlib.Path`만 쓴다. 그래서 Windows의 `\\`와 macOS·Linux의 `/` 차이,
  `바탕 화면`처럼 한글·공백·괄호가 든 경로를 신경 쓰지 않아도 된다.
- 빠른 확인 모드의 폴더(`runs/quick/...`)도 여기서만 정한다. 위치를 바꾸려면 이 파일만 고치면 된다.

저장소 루트는 다음 순서로 찾는다.
1. 환경 변수 `LEXIO_ROOT`가 있으면 그 폴더 (테스트에서 임시 저장소를 쓸 때 사용)
2. 지금 작업 폴더에서 위로 올라가며 `pyproject.toml`과 `src/lexio_rl`이 함께 있는 폴더
3. 이 파일 위치에서 위로 올라가며 같은 조건의 폴더
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT_ENV = "LEXIO_ROOT"
# Q-16(체크포인트 공유 위치)이 정해지기 전에는 이 환경 변수로 공유 폴더를 가리킬 수 있다 (D-66).
CHECKPOINT_ENV = "LEXIO_CHECKPOINT_DIR"

# git에 올리는 실행 목록과 결과 폴더의 위치 (저장소 루트 기준). 위치를 바꾸려면 여기만 고친다.
RUN_LIST_PATH = "experiments/runs.csv"
RESULTS_PATH = "results"

# 실행 ID와 설정 이름처럼 폴더·파일 이름으로 쓰는 이름의 규칙: 영문·숫자로 시작하고 영문·숫자·-·_·.만.
SAFE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _looks_like_repo_root(path: Path) -> bool:
    return (path / "pyproject.toml").is_file() and (path / "src" / "lexio_rl").is_dir()


def find_repo_root() -> Path:
    """저장소 루트 폴더를 찾아 돌려준다. 못 찾으면 무엇을 하면 되는지 알려 주고 멈춘다."""
    override = os.environ.get(ROOT_ENV)
    if override:
        return Path(override).resolve()

    for start in (Path.cwd(), Path(__file__).resolve()):
        for candidate in (start, *start.parents):
            if _looks_like_repo_root(candidate):
                return candidate
    raise FileNotFoundError(
        "저장소 루트를 찾지 못했습니다. lexio-rl 폴더 안에서 실행하거나 "
        f"환경 변수 {ROOT_ENV}에 저장소 경로를 넣어 주세요."
    )


@dataclass(frozen=True)
class RepoPaths:
    """실험 체계가 쓰는 폴더 묶음. 폴더 이름을 바꾸고 싶으면 여기만 고치면 된다.

    | 폴더 | git에 올리나 | 내용 |
    | --- | --- | --- |
    | `experiments/runs.csv` | 올림 | 실행 목록 (누가 무엇을 돌리는지) |
    | `configs/` | 올림 | 설정 파일 (하이퍼파라미터) |
    | `results/<실행 ID>/` | 올림 | 결과 요약 (meta.json, curve.csv, eval.csv ...) |
    | `runs/<실행 ID>/` | 안 올림 | 상세 로그, 학습 중 평가 파일, `--fresh`로 옮긴 옛 결과 (D-50, D-54, D-76) |
    | `runs/quick/` | 안 올림 | 빠른 확인 모드의 결과·로그·체크포인트 (D-65) |
    | `checkpoints/<실행 ID>/` | 안 올림 | 체크포인트. LEXIO_CHECKPOINT_DIR로 바꿀 수 있음 (D-66, Q-16) |
    """

    root: Path

    @classmethod
    def discover(cls) -> "RepoPaths":
        return cls(find_repo_root())

    @property
    def run_list(self) -> Path:
        return self.root / RUN_LIST_PATH

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def results(self) -> Path:
        return self.root / RESULTS_PATH

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def quick(self) -> Path:
        """빠른 확인 모드가 쓰는 모든 것의 뿌리. git에 안 올라간다."""
        return self.runs / "quick"

    def result_dir(self, run_id: str, *, quick: bool = False) -> Path:
        """결과 요약을 둘 폴더."""
        return self.quick / run_id if quick else self.results / run_id

    def log_dir(self, run_id: str, *, quick: bool = False) -> Path:
        """상세 로그를 둘 폴더 (git에 안 올라감)."""
        return self.quick / run_id / "logs" if quick else self.runs / run_id

    def checkpoint_root(self, *, quick: bool = False) -> Path:
        """체크포인트를 둘 폴더. 빠른 확인 모드의 가짜 체크포인트는 본 위치와 섞이지 않게 따로 둔다."""
        if quick:
            return self.quick / "checkpoints"
        override = os.environ.get(CHECKPOINT_ENV)
        return self.resolve_user_path(override) if override else self.root / "checkpoints"

    def replaced_dir(self, run_id: str, *, quick: bool = False) -> Path:
        """`--fresh`로 옆으로 옮긴 이전 결과를 둘 폴더 (git에 안 올라감)."""
        return self.quick / "replaced" / run_id if quick else self.runs / run_id / "replaced"

    def resolve_user_path(self, text: str) -> Path:
        """명령줄에서 받은 경로를 해석한다. 상대 경로면 저장소 루트 기준."""
        path = Path(text)
        return path if path.is_absolute() else self.root / path
