"""저장소 안의 폴더 위치를 한곳에서 정한다 (05-experiments.md 8절 "경로·장치" 규칙).

규칙
- 절대 경로를 코드에 쓰지 않는다. 모든 경로는 "저장소 루트" 기준으로 만든다.
- `pathlib.Path`만 쓴다. 그래서 Windows의 `\\`와 macOS·Linux의 `/` 차이,
  `바탕 화면`처럼 한글·공백이 든 경로를 신경 쓰지 않아도 된다.

저장소 루트는 다음 순서로 찾는다.
1. 환경 변수 `LEXIO_ROOT`가 있으면 그 폴더 (테스트에서 임시 폴더를 쓸 때 사용)
2. 지금 작업 폴더에서 위로 올라가며 `pyproject.toml`과 `src/lexio_rl`이 함께 있는 폴더
3. 이 파일 위치에서 위로 올라가며 같은 조건의 폴더
"""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_ENV = "LEXIO_ROOT"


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
    | `runs/<실행 ID>/` | 안 올림 | 상세 로그, 학습 중 평가 파일 (D-50, D-54) |
    | `runs/quick/<실행 ID>/` | 안 올림 | 빠른 확인 모드의 결과 (가짜 결과가 results/에 섞이지 않게) |
    | `checkpoints/<실행 ID>/` | 안 올림 | 모델 가중치. 공유 위치는 Q-16에서 정함 (checkpoints.py) |
    """

    root: Path

    @classmethod
    def discover(cls) -> "RepoPaths":
        return cls(find_repo_root())

    @property
    def run_list(self) -> Path:
        return self.root / "experiments" / "runs.csv"

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    def result_dir(self, run_id: str, *, quick: bool = False) -> Path:
        """결과 요약을 둘 폴더. 빠른 확인 모드는 git에 안 올라가는 runs/quick/ 아래에 둔다."""
        if quick:
            return self.runs / "quick" / run_id
        return self.results / run_id

    def log_dir(self, run_id: str, *, quick: bool = False) -> Path:
        """상세 로그를 둘 폴더 (git에 안 올라감)."""
        if quick:
            return self.runs / "quick" / run_id / "logs"
        return self.runs / run_id
