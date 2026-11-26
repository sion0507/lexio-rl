"""설정 파일 `configs/<이름>.toml` 읽기 (05-experiments.md 8절 "설정은 파일로", D-75).

규칙
- 실험 값(학습량, 평가 분배 수, 빠른 확인 값 ...)은 **모두 설정 파일에서** 읽는다.
  코드에는 기본값을 두지 않는다. 빠진 값이 있으면 어느 파일에 무엇을 적으면 되는지 알려 주고 멈춘다.
- 모르는 키(오타 등)가 있으면 멈춘다. `totla_rounds`처럼 잘못 쓴 키가 조용히 무시되는 것을 막는다.
- `extends = "공통 설정 파일 이름"`을 쓰면 그 설정 파일을 먼저 읽고 그 위에 이 파일의 값을 덮어쓴다.
  예: `s1-ppo-base.toml`에 공통 값, `s1-ppo-t3.toml`에는 `extends = "s1-ppo-base"`와 엔트로피 계수만.
- 설정 이름은 `configs/` 바로 아래 파일만 가리킬 수 있다 (`../` 같은 경로 금지).
- 평가기는 설정 파일로 고르지 않는다. 정식 실행은 항상 스펙 2 평가 하네스를 쓰고, 가짜 평가기는
  하네스가 없을 때 빠른 확인 모드에서만 실행기가 자동으로 쓴다 (D-65). 가짜 점수가 results/에 들어갈 길을 없앤다.

설정 파일 모양 (예: configs/fake-smoke.toml)

    trainer = "fake"            # 어떤 학습기를 쓸지 (registry.py에 등록된 이름)
    num_players = 3             # 인원 (기본 실험은 3인, D-18)
    total_rounds = 200          # 총 학습 라운드 수 (Q-09). 0이면 학습 없이 평가만
    eval_interval = 100         # 몇 라운드마다 학습 곡선용 평가를 할지

    [evaluation]
    opponents = ["Random"]      # 평가 상대 이름 (스펙 2의 Random·Greedy·Smart)
    curve_deals = 5             # 학습 중 평가에 쓰는 평가 분배 수 (적게)
    final_deals = 20            # 최종 평가 분배 수 (본 실험은 3334 × 좌석 3 = 10,002라운드, D-11)

    [trainer_options]           # 학습기에만 넘기는 값 (없으면 빈 표)

    [quick]                     # 빠른 확인 모드(--quick)에서 덮어쓸 값. 네 개 모두 적어야 함
    total_rounds = 20
    eval_interval = 10
    curve_deals = 1
    final_deals = 1
"""

import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .paths import SAFE_NAME_PATTERN
from .registry import check_trainer_options

# 설정 파일에 쓸 수 있는 키. 여기 없는 키는 오류로 처리한다.
TOP_KEYS = {"extends", "trainer", "num_players", "total_rounds", "eval_interval", "evaluation", "trainer_options", "quick"}
EVALUATION_KEYS = {"opponents", "curve_deals", "final_deals"}
QUICK_KEYS = {"total_rounds", "eval_interval", "curve_deals", "final_deals"}


class ConfigError(ValueError):
    """설정 파일 내용이 잘못됐을 때 내는 오류."""


@dataclass(frozen=True)
class EvaluationSettings:
    opponents: tuple[str, ...]
    curve_deals: int
    final_deals: int


@dataclass(frozen=True)
class ExperimentConfig:
    """설정 파일 하나를 읽은 결과. 실행기(runner.py)는 이것만 보고 움직인다."""

    name: str
    trainer: str
    num_players: int
    total_rounds: int
    eval_interval: int
    evaluation: EvaluationSettings
    trainer_options: dict[str, Any] = field(default_factory=dict)
    quick: bool = False
    chain: tuple[str, ...] = ()     # extends로 이어진 설정 이름들 (공통 → 이 파일 순서)

    def to_dict(self) -> dict[str, Any]:
        """meta.json에 기록할 '실제로 쓴 설정 전체'."""
        return {
            "name": self.name,
            "extends_chain": list(self.chain),
            "trainer": self.trainer,
            "num_players": self.num_players,
            "total_rounds": self.total_rounds,
            "eval_interval": self.eval_interval,
            "evaluation": {
                "opponents": list(self.evaluation.opponents),
                "curve_deals": self.evaluation.curve_deals,
                "final_deals": self.evaluation.final_deals,
            },
            "trainer_options": dict(self.trainer_options),
            "quick": self.quick,
        }


def validate_config_name(name: str) -> str:
    """설정 이름이 configs/ 바로 아래 파일 하나만 가리키는지 확인한다."""
    if not SAFE_NAME_PATTERN.match(name) or ".." in name:
        raise ConfigError(f"설정 이름 {name!r}는 쓸 수 없습니다. 영문·숫자·-·_·.만 쓰고 폴더 경로는 넣지 마세요.")
    return name


def _check_keys(table: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(f"{where}에 모르는 키가 있습니다: {', '.join(unknown)} (쓸 수 있는 키: {', '.join(sorted(allowed))})")


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """공통 설정 파일의 값(base) 위에 덮어쓰기. 표(table)는 키 단위로 합치고, 나머지 값은 통째로 바꾼다."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_toml(configs_dir: Path, name: str) -> dict[str, Any]:
    path = configs_dir / f"{validate_config_name(name)}.toml"
    if not path.is_file():
        raise FileNotFoundError(f"설정 파일이 없습니다: configs/{path.name}")
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"configs/{path.name}의 TOML 형식이 잘못됐습니다: {exc}") from None
    try:
        _check_keys(data, TOP_KEYS, "최상위")
        _check_keys(data.get("evaluation", {}), EVALUATION_KEYS, "[evaluation]")
        _check_keys(data.get("quick", {}), QUICK_KEYS, "[quick]")
    except ConfigError as exc:
        raise ConfigError(f"configs/{path.name}: {exc}") from None
    return data


def resolve_extends(configs_dir: Path, name: str) -> tuple[dict[str, Any], tuple[str, ...]]:
    """extends를 따라가 공통 설정 파일부터 차례로 합친 결과와 그 순서를 돌려준다."""
    chain: list[str] = []
    current = name
    layers: list[dict[str, Any]] = []
    while True:
        if current in chain:
            raise ConfigError(f"extends가 순환합니다: {' → '.join([*chain, current])}")
        chain.append(current)
        data = _read_toml(configs_dir, current)
        layers.append(data)
        parent = data.get("extends")
        if parent is None:
            break
        if not isinstance(parent, str):
            raise ConfigError(f"configs/{current}.toml: extends는 설정 이름(문자열)이어야 합니다")
        current = parent
    merged: dict[str, Any] = {}
    for layer in reversed(layers):            # 가장 공통인 것부터 덮어쓴다
        merged = _merge(merged, {k: v for k, v in layer.items() if k != "extends"})
    return merged, tuple(reversed(chain))


def _int(table: dict[str, Any], key: str, where: str, *, minimum: int) -> int:
    if key not in table:
        raise ConfigError(f"{where}에 {key}를 적어 주세요 (코드에는 기본값이 없습니다)")
    value = table[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{where}의 {key}는 {minimum} 이상의 정수여야 합니다: {value!r}")
    return value


def parse_config(name: str, data: dict[str, Any], *, quick: bool = False, chain: tuple[str, ...] = ()) -> ExperimentConfig:
    """합쳐진 설정 딕셔너리를 검사해서 ExperimentConfig로 바꾼다."""
    evaluation = data.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ConfigError("[evaluation] 표를 적어 주세요")
    quick_table = data.get("quick")
    if not isinstance(quick_table, dict):
        raise ConfigError("[quick] 표를 적어 주세요 (빠른 확인 모드 값: total_rounds, eval_interval, curve_deals, final_deals)")

    # 빠른 확인 모드면 [quick] 값으로 덮어쓴 표에서 읽는다.
    source_top = dict(data)
    source_eval = dict(evaluation)
    if quick:
        for key in QUICK_KEYS:
            if key not in quick_table:
                raise ConfigError(f"[quick]에 {key}를 적어 주세요")
        source_top.update({k: quick_table[k] for k in ("total_rounds", "eval_interval")})
        source_eval.update({k: quick_table[k] for k in ("curve_deals", "final_deals")})

    trainer = data.get("trainer")
    if not isinstance(trainer, str) or not trainer:
        raise ConfigError('trainer(학습기 이름)를 적어 주세요. 예: trainer = "fake"')
    num_players = _int(data, "num_players", "최상위", minimum=3)
    if num_players not in (3, 4, 5):
        raise ConfigError(f"num_players는 3, 4, 5 중 하나여야 합니다: {num_players!r}")

    opponents = source_eval.get("opponents")
    if not isinstance(opponents, list) or not opponents or not all(isinstance(o, str) and o for o in opponents):
        raise ConfigError('[evaluation]의 opponents에 상대 이름 목록을 적어 주세요. 예: ["Random", "Smart"]')
    if len(set(opponents)) != len(opponents):
        raise ConfigError("[evaluation]의 opponents에 같은 이름이 두 번 있습니다")

    trainer_options = data.get("trainer_options", {})
    if not isinstance(trainer_options, dict):
        raise ConfigError("[trainer_options]는 표(table)여야 합니다")

    return ExperimentConfig(
        name=name,
        trainer=trainer,
        num_players=num_players,
        total_rounds=_int(source_top, "total_rounds", "최상위", minimum=0),
        eval_interval=_int(source_top, "eval_interval", "최상위", minimum=1),
        evaluation=EvaluationSettings(
            opponents=tuple(opponents),
            curve_deals=_int(source_eval, "curve_deals", "[evaluation]", minimum=1),
            final_deals=_int(source_eval, "final_deals", "[evaluation]", minimum=1),
        ),
        trainer_options=dict(trainer_options),
        quick=quick,
        chain=chain,
    )


def load_config(configs_dir: Path, name: str, *, quick: bool = False) -> ExperimentConfig:
    """`configs/<name>.toml`을 (extends까지 합쳐) 읽는다. 문제가 있으면 파일 이름과 함께 알려 준다."""
    data, chain = resolve_extends(configs_dir, name)
    try:
        return parse_config(name, data, quick=quick, chain=chain)
    except ConfigError as exc:
        raise ConfigError(f"configs/{name}.toml{' (빠른 확인 모드)' if quick else ''}: {exc}") from None


def validate_all_configs(config_names: Iterable[str], configs_dir: Path) -> None:
    """실행 목록이 가리키는 설정 파일을 모두 정식·빠른 확인 두 모드로 읽어 본다 (D-75).
    하나라도 문제가 있으면 모아서 한 번에 알려 준다. 몇 시간 학습한 뒤에야 다른 설정 파일의 오류를 알게 되는 일을 막는다."""
    problems = []
    for name in sorted(set(config_names)):
        for quick in (False, True):
            try:
                config = load_config(configs_dir, name, quick=quick)
            except (ConfigError, FileNotFoundError) as exc:
                problems.append(str(exc))
                break
        else:
            # [trainer_options]는 빠른 확인 모드에서도 같으므로 한 번만 검사한다.
            try:
                check_trainer_options(config.trainer, config.trainer_options)
            except (ValueError, TypeError) as exc:
                problems.append(f"configs/{name}.toml [trainer_options]: {exc}")
    if problems:
        raise ConfigError("실행 목록이 가리키는 설정 파일에 문제가 있습니다:\n  - " + "\n  - ".join(problems))
