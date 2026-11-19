"""스펙 2의 평가 하네스를 Evaluator 약속에 맞춰 부르는 어댑터.

스펙 2와 스펙 3의 경계
- 스펙 2 (평가 하네스 `lexio_rl.evaluation.evaluate`): 평가 분배·좌석 회전으로 대국을 돌리고
  eval.csv, eval_deals.csv.gz를 **만든다**.
- 스펙 3 (여기): 언제·어떤 상대와·몇 분배로 평가할지 정하고, 하네스를 **부르고**,
  결과를 results/<실행 ID>/에 **놓는다**. 평가 로직은 다시 짜지 않는다.

하네스는 아직 main에 합쳐지지 않은 `9-evaluation-harness` 브랜치에 있다.
그래서 하네스를 "실행할 때" 불러오고(import), 없으면 무엇이 필요한지 알려 준다.
하네스의 함수 이름이나 반환값이 바뀌면 이 파일만 고치면 된다.
"""

import importlib
import importlib.util
from collections.abc import Sequence
from pathlib import Path

from .interfaces import AgentFactory, EvalSummary
from .registry import resolve_opponent

HARNESS_MODULE = "lexio_rl.evaluation"


def harness_available() -> bool:
    """스펙 2의 평가 하네스가 설치돼 있는지 (9-evaluation-harness가 합쳐졌는지)."""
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
    ) -> list[EvalSummary]:
        if not harness_available():
            raise RuntimeError(
                "스펙 2의 평가 하네스(lexio_rl.evaluation)가 없습니다. "
                "9-evaluation-harness 브랜치가 main에 합쳐진 뒤 실행하거나, "
                "빠른 확인만 하려면 --quick (가짜 평가기 자동 사용)으로 실행하세요."
            )
        harness = importlib.import_module(HARNESS_MODULE)
        # 설정 파일의 상대 이름("Random" 등)을 에이전트 생성 함수로 바꿔서 넘긴다.
        opponent_factories = [resolve_opponent(name) for name in opponents]
        metrics = harness.evaluate(
            agent_factory, opponent_factories, output_dir,
            num_players=num_players, num_deals=num_deals,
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
