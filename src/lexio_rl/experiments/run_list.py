"""실행 목록 파일 `experiments/runs.csv` 읽기·검사·상태 바꾸기 (05-experiments.md 8절 흐름 1·2번, D-28).

실행 목록의 한 줄 = 실행 하나 = "실험 이름 × 설정 × 시드" 하나다.

열 설명
| 열 | 예시 | 뜻 |
| --- | --- | --- |
| run_id | `S1-PPO-s1-ppo-t3-s2` | 실행 ID. 반드시 `<experiment>-<config>-s<seed>` 모양 (D-75). 폴더 이름으로도 씀 |
| experiment | `S1-PPO` | 실험 이름. 같은 실험·설정의 여러 시드를 합칠 때 묶는 기준 |
| config | `s1-ppo-t3` | 설정 파일 이름. `configs/<config>.toml`을 읽음. 목록을 읽는 명령은 모든 설정 파일을 읽어 검사함 (`config.validate_all_configs`) |
| seed | `2` | 학습 시드. D-74에 따라 0 이상 2**64 미만 정수만 |
| owner | `이영경` | 담당자. 시작 전에 적고 커밋해서 두 사람이 같은 실행을 돌리지 않게 함 |
| status | `대기` | `대기` / `실행 중` / `완료` |
| depends_on | `S1-best-s1;S2-Oracle-s1` | 먼저 끝나야 하는 실행 ID. 여러 개면 `;`로 구분. 없으면 빈칸 |
| note | | 자유 메모 |

파일 인코딩은 BOM이 붙은 UTF-8(`utf-8-sig`)로 쓴다. 그래야 Windows 엑셀로 열어도 한글이 안 깨진다.
읽을 때는 BOM이 있든 없든 모두 읽는다.
"""

import csv
import io
import os
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from ..evaluation import TRAINING_SEED_LIMIT
from .paths import RUN_LIST_PATH, SAFE_NAME_PATTERN

COLUMNS = ("run_id", "experiment", "config", "seed", "owner", "status", "depends_on", "note")

STATUS_WAITING = "대기"
STATUS_RUNNING = "실행 중"
STATUS_DONE = "완료"
STATUSES = (STATUS_WAITING, STATUS_RUNNING, STATUS_DONE)

# D-63·D-74: 학습 시드는 0 <= seed < 2**64. 기준값은 평가 하네스와 같은 상수 하나를 쓴다.
# 평가 분배(2**256 이상)·Smart 개발·확인 분배(2**512·2**768)와 겹치지 않게 하는 경계다.


class RunListError(ValueError):
    """실행 목록 파일의 내용이 잘못됐을 때 내는 오류. 메시지에 몇 번째 줄인지 적는다."""


@dataclass(frozen=True)
class RunSpec:
    """실행 목록의 한 줄."""

    run_id: str
    experiment: str
    config: str
    seed: int
    owner: str = ""
    status: str = STATUS_WAITING
    depends_on: tuple[str, ...] = ()
    note: str = ""

    def to_row(self) -> dict[str, str]:
        """CSV에 쓸 수 있게 모든 값을 문자열로 바꾼다."""
        return {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "config": self.config,
            "seed": str(self.seed),
            "owner": self.owner,
            "status": self.status,
            "depends_on": ";".join(self.depends_on),
            "note": self.note,
        }


def validate_run_id(run_id: str) -> str:
    if not SAFE_NAME_PATTERN.match(run_id):
        raise RunListError(
            f"실행 ID {run_id!r}는 쓸 수 없습니다. 영문·숫자로 시작하고 영문·숫자·-·_·.만 쓰세요."
        )
    return run_id


def expected_run_id(experiment: str, config: str, seed: int) -> str:
    """실행 ID 규칙 (D-75): 이름만 보고도 어떤 실험·설정·시드인지 알 수 있게 한다."""
    return f"{experiment}-{config}-s{seed}"


def validate_seed(seed: int) -> int:
    if not 0 <= seed < TRAINING_SEED_LIMIT:
        raise RunListError(f"학습 시드는 0 이상 2**64 미만이어야 합니다 (D-74): {seed}")
    return seed


def _parse_row(row: dict[str, str | None], line: int) -> RunSpec:
    """CSV 한 줄(딕셔너리)을 RunSpec으로 바꾼다. 잘못된 값이 있으면 줄 번호와 함께 알려 준다."""

    def cell(name: str) -> str:
        return (row.get(name) or "").strip()

    try:
        run_id = validate_run_id(cell("run_id"))
        for required in ("experiment", "config", "seed"):
            if not cell(required):
                raise RunListError(f"{required} 칸이 비어 있습니다")
        try:
            seed = int(cell("seed"))
        except ValueError:
            raise RunListError(f"seed는 정수여야 합니다: {cell('seed')!r}") from None
        status = cell("status") or STATUS_WAITING
        if status not in STATUSES:
            raise RunListError(f"status는 {' / '.join(STATUSES)} 중 하나여야 합니다: {status!r}")
        depends_on = tuple(part.strip() for part in cell("depends_on").split(";") if part.strip())
        expected = expected_run_id(cell("experiment"), cell("config"), seed)
        if run_id != expected:
            raise RunListError(f"실행 ID는 <experiment>-<config>-s<seed> 모양이어야 합니다: {run_id!r} 대신 {expected!r}")
        return RunSpec(
            run_id=run_id,
            experiment=cell("experiment"),
            config=cell("config"),
            seed=validate_seed(seed),
            owner=cell("owner"),
            status=status,
            depends_on=depends_on,
            note=cell("note"),
        )
    except RunListError as exc:
        raise RunListError(f"실행 목록 {line}번째 줄: {exc}") from None


def check_consistency(runs: Sequence[RunSpec]) -> None:
    """목록 전체를 검사한다: 실행 ID 중복, 없는 선행 실행, 자기 자신이나 순환을 선행으로 둔 경우."""
    by_id: dict[str, RunSpec] = {}
    for run in runs:
        if run.run_id in by_id:
            raise RunListError(f"실행 ID가 두 번 나옵니다: {run.run_id}")
        by_id[run.run_id] = run

    for run in runs:
        for dependency in run.depends_on:
            if dependency not in by_id:
                raise RunListError(f"{run.run_id}의 선행 실행 {dependency}가 목록에 없습니다")

    # 순환 검사: A가 B를 기다리고 B가 A를 기다리면 영원히 시작할 수 없음.
    visiting: set[str] = set()
    finished: set[str] = set()

    def visit(run_id: str, chain: tuple[str, ...]) -> None:
        if run_id in finished:
            return
        if run_id in visiting:
            loop = " → ".join((*chain, run_id))
            raise RunListError(f"선행 실행이 순환합니다: {loop}")
        visiting.add(run_id)
        for dependency in by_id[run_id].depends_on:
            visit(dependency, (*chain, run_id))
        visiting.discard(run_id)
        finished.add(run_id)

    for run in runs:
        visit(run.run_id, ())


def load_run_list(path: Path) -> list[RunSpec]:
    """실행 목록 파일을 읽고 검사한 뒤 RunSpec 목록으로 돌려준다."""
    if not path.is_file():
        raise FileNotFoundError(f"실행 목록 파일이 없습니다: {path}")
    return parse_run_list(path.read_text(encoding="utf-8-sig"))


def parse_run_list(text: str) -> list[RunSpec]:
    """실행 목록 내용(문자열)을 검사해 RunSpec 목록으로 바꾼다. 커밋된 목록(git show)을 읽을 때도 쓴다."""
    reader = csv.DictReader(io.StringIO(text.removeprefix("\ufeff"), newline=""))
    missing = [column for column in ("run_id", "experiment", "config", "seed") if column not in (reader.fieldnames or ())]
    if missing:
        raise RunListError(f"실행 목록에 필요한 열이 없습니다: {', '.join(missing)}")
    # 첫 줄은 열 이름이므로 데이터는 2번째 줄부터 시작한다. 빈 줄은 건너뛴다.
    runs = [
        _parse_row(row, line)
        for line, row in enumerate(reader, start=2)
        if any((value or "").strip() for value in row.values() if isinstance(value, str))
    ]
    check_consistency(runs)
    return runs


def save_run_list(path: Path, runs: Iterable[RunSpec]) -> None:
    """실행 목록을 파일에 쓴다. 쓰다가 컴퓨터가 꺼져도 원래 파일이 망가지지 않게
    임시 파일에 다 쓴 뒤 한 번에 바꿔치기한다."""
    runs = list(runs)
    check_consistency(runs)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(run.to_row() for run in runs)
    temporary.replace(path)


def find_run(runs: Sequence[RunSpec], run_id: str) -> RunSpec:
    for run in runs:
        if run.run_id == run_id:
            return run
    raise KeyError(f"실행 목록에 {run_id}가 없습니다. {RUN_LIST_PATH}를 확인하세요.")


LOCK_TIMEOUT_SECONDS = 60


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    """한 컴퓨터에서 여러 실행이 동시에 목록을 고쳐도 서로의 변경을 잃지 않게 잠근다 (Windows에서도 동작)."""
    lock = path.with_name(path.name + ".lock")
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    while True:
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise RunListError(
                    f"{lock}가 {LOCK_TIMEOUT_SECONDS}초 넘게 남아 있습니다. 실행 중인 명령이 없으면 이 파일을 지우세요."
                ) from None
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(descriptor)
        os.unlink(lock)


def _update(path: Path, run_id: str, **changes: str) -> RunSpec:
    with _locked(path):
        runs = load_run_list(path)
        updated = None
        for index, run in enumerate(runs):
            if run.run_id == run_id:
                updated = replace(run, **changes)
                runs[index] = updated
        if updated is None:
            raise KeyError(f"실행 목록에 {run_id}가 없습니다")
        save_run_list(path, runs)
    return updated


def set_status(path: Path, run_id: str, status: str) -> RunSpec:
    """한 실행의 상태를 바꿔 파일에 저장하고, 바뀐 줄을 돌려준다."""
    if status not in STATUSES:
        raise RunListError(f"status는 {' / '.join(STATUSES)} 중 하나여야 합니다: {status!r}")
    return _update(path, run_id, status=status)


def assign(path: Path, run_id: str, owner: str) -> RunSpec:
    """한 실행의 담당자를 정한다. 시작 전에 담당을 적고 커밋해서 두 사람이 같은 실행을 돌리지 않게 한다."""
    owner = owner.strip()
    if not owner or "," in owner:
        raise RunListError(f"담당자 이름이 비어 있거나 쉼표가 들어 있습니다: {owner!r}")
    return _update(path, run_id, owner=owner)
