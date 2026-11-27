"""스펙 2의 평가 하네스를 Evaluator 약속에 맞춰 부르는 어댑터.

스펙 2와 스펙 3의 경계
- 스펙 2 (평가 하네스 `lexio_rl.evaluation.evaluate`): 평가 분배·좌석 회전으로 대국을 돌리고
  eval.csv, eval_deals.csv.gz를 **만든다**.
- 스펙 3 (여기): 언제·어떤 상대와·몇 분배로 평가할지 정하고, 하네스를 **부르고**,
  결과를 results/<실행 ID>/에 **놓는다**. 평가 로직은 다시 짜지 않는다.

하네스(#9)는 main에 합쳐져 있다. 그래도 하네스를 "실행할 때" 불러오고(import),
없으면(설치가 깨졌거나 하네스 없이 시험할 때) 무엇이 필요한지 알려 준다.
하네스의 함수 이름이나 반환값이 바뀌면 이 파일만 고치면 된다.
"""

import importlib
import importlib.util
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .interfaces import AgentFactory, EvalSummary
from .registry import resolve_opponent

HARNESS_MODULE = "lexio_rl.evaluation"


def harness_available() -> bool:
    """스펙 2의 평가 하네스(`lexio_rl.evaluation`)를 불러올 수 있는지."""
    return importlib.util.find_spec(HARNESS_MODULE) is not None


class HarnessEvaluator:
    """`lexio_rl.evaluation.evaluate`를 그대로 불러 쓰는 평가기."""

    def evaluate(
        self,
        agent_factory: AgentFactory,
        opponents: Sequence[str],
        output_dir: Path,
        *,
        num_players: int,
        num_deals: int,
        observer: Callable[[Any], None] | None = None,
    ) -> list[EvalSummary]:
        """`observer`는 평가 에이전트의 결정마다 하네스의 DecisionRecord를 받는다 (스펙 5-1).
        실제 패는 `privileged = True`를 선언한 에이전트(Oracle)에만 하네스가 직접 넘긴다."""
        if not harness_available():
            raise RuntimeError(
                "스펙 2의 평가 하네스(lexio_rl.evaluation)가 없습니다. "
                "main을 받아 설치(uv sync)를 확인하거나, "
                "빠른 확인만 하려면 --quick (가짜 평가기 자동 사용)으로 실행하세요."
            )
        harness = importlib.import_module(HARNESS_MODULE)
        # 설정 파일의 상대 이름("Random" 등)을 에이전트 생성 함수로 바꿔서 넘긴다.
        opponent_factories = [resolve_opponent(name) for name in opponents]
        extra = {} if observer is None else {"observer": observer}
        metrics = harness.evaluate(
            agent_factory, opponent_factories, output_dir,
            num_players=num_players, num_deals=num_deals, **extra,
        )
        return [
            EvalSummary(
                opponent=m.opponent,
                rounds=m.rounds,
                mean_score=m.mean_score,
                score_std=m.score_std,
                win_rate=m.win_rate,
                decision_time_seconds=m.decision_time_seconds,
            )
            for m in metrics
        ]
