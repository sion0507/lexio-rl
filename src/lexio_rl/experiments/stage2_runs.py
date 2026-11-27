"""2단계 실행 목록 검사: S2-B0 실행이 재평가하는 1단계 B0 실행과 맞는지 (D-104).

S2-B0는 B0 정책을 고정하고 같은 평가를 다시 돌려 `eval.csv`가 1단계 평가와 같아야 한다.
그래서 목록을 읽는 모든 명령이 (설정 파일 검사와 함께) 학습 시작 전에 아래를 확인한다.

- `depends_on` = 그 실행의 `oracle_reference` + 1단계 B0 실행 하나
- B0 실행의 시드가 S2-B0 실행의 시드와 같음
- 인원과 최종 평가 설정(상대, 평가 분배 수)이 정식·빠른 확인 두 모드 모두 B0 실행과 같음
"""

from collections.abc import Sequence
from pathlib import Path

from ..stage2_names import B0_PROBE_TRAINER, ORACLE_REFERENCE_OPTION
from .config import ConfigError, ExperimentConfig, load_config
from .run_list import RunSpec

MODES = (False, True)   # 정식, 빠른 확인


def _final_evaluation(config: ExperimentConfig) -> dict[str, object]:
    return {
        "num_players": config.num_players,
        "[evaluation] opponents": config.evaluation.opponents,
        "[evaluation] final_deals": config.evaluation.final_deals,
    }


def check_b0_probe_runs(runs: Sequence[RunSpec], configs_dir: Path) -> None:
    """S2-B0 실행과 그 B0 실행이 어긋나면 모아서 ConfigError를 낸다. 설정 파일은 이미 검사된 것으로 본다."""
    cache: dict[tuple[str, bool], ExperimentConfig] = {}

    def config(name: str, quick: bool) -> ExperimentConfig:
        if (name, quick) not in cache:
            cache[(name, quick)] = load_config(configs_dir, name, quick=quick)
        return cache[(name, quick)]

    by_id = {run.run_id: run for run in runs}
    problems = []
    for run in runs:
        if config(run.config, False).trainer != B0_PROBE_TRAINER:
            continue
        reference = config(run.config, False).trainer_options.get(ORACLE_REFERENCE_OPTION)
        b0_runs = [dependency for dependency in run.depends_on if dependency != reference]
        if reference not in run.depends_on or len(b0_runs) != 1:
            problems.append(f"{run.run_id}: depends_on은 1단계 B0 실행 하나와 {reference}(oracle_reference)여야 합니다")
            continue
        b0 = by_id[b0_runs[0]]
        if b0.seed != run.seed:
            problems.append(f"{run.run_id}: B0 실행 {b0.run_id}와 시드가 다릅니다 (B0 {b0.seed}, 이 실행 {run.seed})")
        for quick in MODES:
            mine, theirs = _final_evaluation(config(run.config, quick)), _final_evaluation(config(b0.config, quick))
            for key in mine:
                if mine[key] != theirs[key]:
                    mode = "빠른 확인 모드 " if quick else ""
                    problems.append(
                        f"{run.run_id}: {mode}{key}가 B0 실행 {b0.run_id}와 다릅니다 ({mine[key]} ≠ {theirs[key]}). "
                        "재평가가 1단계 평가와 같으려면 같게 둡니다"
                    )
    if problems:
        raise ConfigError("S2-B0 실행이 B0 실행과 맞지 않습니다 (D-104):\n  - " + "\n  - ".join(problems))
