"""규칙 기반 봇을 학습 없이 평가만 받게 하는 "학습기" (#15 규칙 기반 스모크).

설정 파일에서 `trainer = "rule_bot"`, `[trainer_options] bot = "Random"`처럼 고르면
실행기는 평소처럼 돌지만 학습은 하지 않는다. `total_rounds = 0`이면 학습 곡선에 0라운드 점 하나와
최종 평가만 남는다. 실행 체계와 스펙 2 평가 하네스가 실제 파일까지 맞물리는지 확인하는 데 쓴다.
"""

import json
from collections.abc import Mapping
from pathlib import Path

from .interfaces import AgentFactory, TrainingContext
from .registry import resolve_opponent

STATE_FILE = "rule_bot.json"


class RuleBotTrainer:
    def __init__(self, context: TrainingContext) -> None:
        bot = context.options.get("bot")
        if not isinstance(bot, str) or not bot:
            raise ValueError('rule_bot 학습기는 [trainer_options]에 bot = "Random"처럼 봇 이름이 필요합니다')
        self.bot = bot
        self.factory = resolve_opponent(bot)   # 없는 봇이면 여기서 바로 알려 줌

    def train(self, num_rounds: int) -> Mapping[str, float]:
        return {}   # 규칙 기반 봇은 학습하지 않는다

    def save(self, directory: Path) -> None:
        (directory / STATE_FILE).write_text(json.dumps({"bot": self.bot}), encoding="utf-8")

    def load(self, directory: Path) -> None:
        saved = json.loads((directory / STATE_FILE).read_text(encoding="utf-8"))["bot"]
        if saved != self.bot:
            raise ValueError(f"체크포인트의 봇({saved})과 설정 파일의 봇({self.bot})이 다릅니다")

    def agent_factory(self) -> AgentFactory:
        return self.factory
