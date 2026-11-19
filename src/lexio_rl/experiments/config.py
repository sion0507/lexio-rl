"""설정 파일 `configs/<이름>.toml` 읽기 (05-experiments.md 8절 "설정은 파일로").

하이퍼파라미터를 코드에 직접 쓰지 않고 설정 파일에서 읽는다. 형식은 TOML이다.
TOML은 Python 3.11부터 표준 라이브러리(`tomllib`)로 읽을 수 있어 새 의존성이 없고,
JSON과 달리 `#` 주석을 달 수 있어서 "왜 이 값인지"를 파일 안에 적어 둘 수 있다.

설정 파일 모양 (예: configs/fake-smoke.toml)

    trainer = "fake"            # 어떤 학습기를 쓸지 (registry.py에 등록된 이름)
    num_players = 3             # 인원 (기본 실험은 3인, D-18)
    total_rounds = 2000         # 총 학습 라운드 수 (Q-09)
    eval_interval = 500         # 몇 라운드마다 학습 곡선용 평가를 할지

    [evaluation]
    opponents = ["Random"]      # 평가 상대 이름 (스펙 2의 Random·Greedy·Smart)
    curve_deals = 100           # 학습 중 평가에 쓰는 평가 분배 수 (적게)
    final_deals = 3334          # 최종 평가 분배 수. 3334 × 좌석 3 = 10,002라운드 (D-11)

    [trainer_options]           # 학습기에만 넘기는 값 (학습률, 엔트로피 계수 등)
    learning_rate = 0.0003

    [quick]                     # 빠른 확인 모드에서 위 값을 덮어씀
    total_rounds = 20
    eval_interval = 10
    curve_deals = 1
    final_deals = 1
"""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 빠른 확인 모드에서 [quick] 표가 없을 때 쓰는 기본값. 몇 분 안에 끝나도록 아주 작게 둔다.
DEFAULT_QUICK_OVERRIDES: dict[str, int] = {
    "total_rounds": 20,
    "eval_interval": 10,
    "curve_deals": 1,
    "final_deals": 1,
}


class ConfigError(ValueError):
    """설정 파일 내용이 잘못됐을 때 내는 오류."""


@dataclass(frozen=True)
class EvaluationSettings:
    opponents: tuple[str, ...] = ("Random", "Greedy", "Smart")
    curve_deals: int = 100
    final_deals: int = 3334
    # "harness" = 스펙 2의 평가 하네스(lexio_rl.evaluation)를 씀. "fake" = 테스트용 가짜 평가기.
    evaluator: str = "harness"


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
    # meta.json에 그대로 남기기 위한 원본 내용
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """meta.json에 기록할 '실제로 쓴 설정 전체'."""
        return {
            "name": self.name,
            "trainer": self.trainer,
            "num_players": self.num_players,
            "total_rounds": self.total_rounds,
            "eval_interval": self.eval_interval,
            "evaluation": {
                "opponents": list(self.evaluation.opponents),
                "curve_deals": self.evaluation.curve_deals,
                "final_deals": self.evaluation.final_deals,
                "evaluator": self.evaluation.evaluator,
            },
            "trainer_options": dict(self.trainer_options),
            "quick": self.quick,
        }


def _positive_int(table: dict[str, Any], key: str, default: int | None = None) -> int:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{key}는 1 이상의 정수여야 합니다: {value!r}")
    return value


def parse_config(name: str, data: dict[str, Any], *, quick: bool = False) -> ExperimentConfig:
    """TOML을 읽은 딕셔너리를 검사해서 ExperimentConfig로 바꾼다."""
    # 빠른 확인 모드면 [quick] 표의 값으로 덮어쓴다 (없으면 기본값).
    overrides: dict[str, Any] = {}
    if quick:
        overrides = {**DEFAULT_QUICK_OVERRIDES, **data.get("quick", {})}

    top = {**data, **{k: v for k, v in overrides.items() if k in ("total_rounds", "eval_interval")}}
    evaluation_table = {
        **data.get("evaluation", {}),
        **{k: v for k, v in overrides.items() if k in ("curve_deals", "final_deals", "evaluator")},
    }

    trainer = top.get("trainer")
    if not isinstance(trainer, str) or not trainer:
        raise ConfigError("trainer(학습기 이름)를 적어 주세요. 예: trainer = \"fake\"")

    num_players = top.get("num_players", 3)
    if num_players not in (3, 4, 5):
        raise ConfigError(f"num_players는 3, 4, 5 중 하나여야 합니다: {num_players!r}")

    total_rounds = _positive_int(top, "total_rounds")
    eval_interval = _positive_int(top, "eval_interval", total_rounds)

    opponents = evaluation_table.get("opponents", list(EvaluationSettings.opponents))
    if not isinstance(opponents, list) or not opponents or not all(isinstance(o, str) for o in opponents):
        raise ConfigError("evaluation.opponents는 상대 이름 목록이어야 합니다. 예: [\"Random\", \"Smart\"]")
    if len(set(opponents)) != len(opponents):
        raise ConfigError("evaluation.opponents에 같은 이름이 두 번 있습니다")

    evaluator = evaluation_table.get("evaluator", EvaluationSettings.evaluator)
    if evaluator not in ("harness", "fake"):
        raise ConfigError(f"evaluation.evaluator는 harness 또는 fake여야 합니다: {evaluator!r}")

    evaluation = EvaluationSettings(
        opponents=tuple(opponents),
        curve_deals=_positive_int(evaluation_table, "curve_deals", EvaluationSettings.curve_deals),
        final_deals=_positive_int(evaluation_table, "final_deals", EvaluationSettings.final_deals),
        evaluator=evaluator,
    )
    trainer_options = data.get("trainer_options", {})
    if not isinstance(trainer_options, dict):
        raise ConfigError("[trainer_options]는 표(table)여야 합니다")

    return ExperimentConfig(
        name=name,
        trainer=trainer,
        num_players=num_players,
        total_rounds=total_rounds,
        eval_interval=eval_interval,
        evaluation=evaluation,
        trainer_options=dict(trainer_options),
        quick=quick,
        raw=data,
    )


def load_config(configs_dir: Path, name: str, *, quick: bool = False) -> ExperimentConfig:
    """`configs/<name>.toml`을 읽는다. 파일이 없거나 형식이 틀리면 파일 이름과 함께 알려 준다."""
    path = configs_dir / f"{name}.toml"
    if not path.is_file():
        raise FileNotFoundError(f"설정 파일이 없습니다: {path}")
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path.name}의 TOML 형식이 잘못됐습니다: {exc}") from None
    try:
        return parse_config(name, data, quick=quick)
    except ConfigError as exc:
        raise ConfigError(f"{path.name}: {exc}") from None
