"""이름 → 실제 객체 찾기: 설정 파일의 `trainer = "..."`와 `opponents = [...]`를 해석한다.

학습기 등록 방법 (스펙 4에서 할 일)
    TRAINERS 딕셔너리에 한 줄 추가: "설정 파일에 쓸 이름": "모듈 경로:클래스 이름"
    예) "ppo": "lexio_rl.training.ppo:PPOTrainer"

    문자열로 적어 두는 이유: 실행할 때 필요한 학습기만 불러오기 위해서다.
    PPO를 돌릴 때 Q-learning 코드나 PyTorch 같은 무거운 모듈을 미리 불러오지 않는다.

평가 상대 (스펙 2가 만든 것)
    OPPONENTS의 이름은 평가 하네스가 eval.csv에 적는 상대 이름(agent.name)과 같게 둔다.
    Random·Greedy·Smart 모두 스펙 2(#9·#10·#11)에서 구현됐다. Smart는 D-73으로 동결된 SmartD-v1이다.
"""

import importlib
from collections.abc import Callable
from typing import Any

from .interfaces import AgentFactory, TrainerFactory

TRAINERS: dict[str, str | TrainerFactory] = {
    "fake": "lexio_rl.experiments.fake:FakeTrainer",
    "rule_bot": "lexio_rl.experiments.rule_bot:RuleBotTrainer",
    "mc_q": "lexio_rl.training.mc_q:MonteCarloQTrainer",
    "sarsa": "lexio_rl.training.sarsa:SarsaTrainer",
    "q_learning": "lexio_rl.training.q_learning:QLearningTrainer",
    "ppo": "lexio_rl.training.ppo:PPOTrainer",
    # PPO 최종 체크포인트를 argmax로 평가만 하는 실행 줄용 (D-33 보조 결과, D-85)
    "ppo_argmax": "lexio_rl.training.ppo:PPOArgmaxEvaluator",
}

OPPONENTS: dict[str, str | AgentFactory] = {
    "Random": "lexio_rl.agents:RandomAgent",
    "Greedy": "lexio_rl.agents:GreedyAgent",
    "Smart": "lexio_rl.agents:SmartAgent",
}


def _load(target: str | Callable[..., Any], what: str, hint: str) -> Callable[..., Any]:
    """"모듈:이름" 문자열이면 그 모듈을 불러와 이름을 찾고, 이미 함수·클래스면 그대로 돌려준다."""
    if not isinstance(target, str):
        return target
    module_name, _, attribute = target.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name is not None and module_name.startswith(exc.name):
            raise LookupError(f"{what}의 모듈 {module_name}이 아직 없습니다. {hint}") from None
        raise
    try:
        return getattr(module, attribute)
    except AttributeError:
        raise LookupError(f"{what} {attribute}가 {module_name}에 아직 없습니다. {hint}") from None


def get_trainer_factory(name: str) -> TrainerFactory:
    if name not in TRAINERS:
        known = ", ".join(sorted(TRAINERS))
        raise LookupError(f"학습기 {name!r}가 등록돼 있지 않습니다. 등록된 이름: {known} (registry.py)")
    return _load(TRAINERS[name], f"학습기 {name}", "스펙 4에서 구현할 부분입니다.")


def resolve_opponent(name: str) -> AgentFactory:
    if name not in OPPONENTS:
        known = ", ".join(OPPONENTS)
        raise LookupError(f"평가 상대 {name!r}를 모릅니다. 쓸 수 있는 이름: {known}")
    return _load(OPPONENTS[name], f"평가 상대 {name}", "lexio_rl.agents에 있어야 하는 상대입니다. main을 받아 설치(uv sync)를 확인하세요.")


def register_trainer(name: str, factory: str | TrainerFactory) -> None:
    """코드에서 학습기를 등록한다 (주로 테스트용)."""
    TRAINERS[name] = factory


def register_opponent(name: str, factory: str | AgentFactory) -> None:
    OPPONENTS[name] = factory
