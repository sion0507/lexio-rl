"""학습 중 상세 로그 기록 (D-54).

규칙
- 상세 로그는 각자 컴퓨터의 `runs/<실행 ID>/`에만 남기고 git에 올리지 않는다.
- 형식은 CSV. 코드는 반드시 `Recorder` 인터페이스 하나를 거쳐 기록한다.
  나중에 TensorBoard 같은 도구가 필요해지면 `Recorder`를 구현한 새 클래스만 추가하면 되고,
  학습 코드는 고칠 필요가 없다. W&B는 쓰지 않는다 (계정이 필요해서).

CSV는 "긴 형식"으로 쓴다: 한 줄에 (라운드 수, 항목 이름, 값) 하나.
학습기마다 기록하는 항목이 달라도(PPO는 entropy, Q 학습은 td_error ...) 열을 미리 정할 필요가 없다.
엑셀이나 pandas의 피벗으로 쉽게 표 모양으로 바꿀 수 있다.
"""

import csv
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

LOG_FILE = "train_log.csv"
LOG_COLUMNS = ("rounds", "key", "value")


class Recorder(Protocol):
    """기록 인터페이스. 학습기는 `log(라운드 수, {"loss": 0.1, ...})`만 부르면 된다."""

    def log(self, rounds: int, values: Mapping[str, float]) -> None: ...

    def close(self) -> None: ...


class CsvRecorder:
    """`runs/<실행 ID>/train_log.csv`에 이어 쓰는 기록기.

    이어서 돌리기(체크포인트에서 재시작)를 하면, 마지막 체크포인트 이후에 쓴 줄은
    다시 학습하면서 또 쓰이므로 `truncate_after`로 지운 뒤 이어 쓴다.
    """

    def __init__(self, directory: Path, *, truncate_after: int | None = None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / LOG_FILE
        if truncate_after is not None and self.path.is_file():
            _keep_rows_up_to(self.path, truncate_after)
        is_new = not self.path.is_file()
        self._file = self.path.open("a", encoding="utf-8", newline="")
        self._writer = csv.writer(self._file, lineterminator="\n")
        if is_new:
            self._writer.writerow(LOG_COLUMNS)

    def log(self, rounds: int, values: Mapping[str, float]) -> None:
        for key, value in values.items():
            value = float(value)
            if not math.isfinite(value):
                # NaN·무한대는 학습이 발산했다는 신호일 수 있으므로 그대로 남긴다.
                self._writer.writerow((rounds, key, str(value)))
            else:
                self._writer.writerow((rounds, key, repr(value)))
        self._file.flush()   # 컴퓨터가 갑자기 꺼져도 여기까지는 남도록 바로 디스크에 씀

    def close(self) -> None:
        self._file.close()


class NullRecorder:
    """아무것도 기록하지 않는 기록기 (테스트용)."""

    def log(self, rounds: int, values: Mapping[str, float]) -> None:
        pass

    def close(self) -> None:
        pass


def _keep_rows_up_to(path: Path, max_rounds: int) -> None:
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    header, body = rows[:1], rows[1:]
    kept = [row for row in body if row and int(row[0]) <= max_rounds]
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows(header + kept)
