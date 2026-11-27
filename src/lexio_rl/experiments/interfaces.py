"""실행기와 학습기·평가기 사이의 약속(인터페이스).

실행기(runner.py)는 "무엇을 어떻게 학습하는지"를 전혀 모른다. 아래 약속만 지키면
PPO든 Q-learning이든 belief가 붙은 정책이든 같은 실행기로 돌릴 수 있다.

    실행기 ──► Trainer.train(라운드 수)      "이만큼 더 학습해"
          ──► Trainer.save(폴더) / load(폴더)  "체크포인트 저장/불러오기"
          ──► Trainer.agent_factory()        "평가받을 에이전트를 만드는 함수를 줘"
          ──► Evaluator.evaluate(...)        "이 에이전트를 이 상대들과 평가해"

스펙 4(PPO·MC Q·SARSA·Q-learning)는 Trainer를 구현해서 registry.py에 등록하면 끝이다.
평가는 스펙 2의 평가 하네스가 맡고, 실행기는 Evaluator 약속을 통해서만 부른다
(evaluation_adapter.py). 그래서 스펙 2가 바뀌어도 어댑터 한 파일만 고치면 된다.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .recorder import Recorder

# 스펙 2의 에이전트 약속(lexio_rl.agents.Agent)을 따르는 객체를 만드는 함수.
# 에이전트는 `name` 속성과 `select_action(observation, legal_actions, rng)` 메서드를 가진다.
# 평가 하네스가 라운드·좌석마다 새 에이전트를 만들기 때문에 "객체"가 아니라 "만드는 함수"를 넘긴다.
AgentFactory = Callable[[], Any]


@dataclass(frozen=True)
class TrainingContext:
    """실행기가 학습기를 만들 때 넘겨주는 정보 묶음."""

    run_id: str
    seed: int                       # 학습 시드 (0 <= seed < 2**64, D-74)
    num_players: int                # 인원 (기본 3)
    device: str                     # "cpu" / "cuda" / "mps" (environment_info.select_device)
    options: Mapping[str, Any]      # 설정 파일의 [trainer_options] 표
    recorder: Recorder              # 상세 로그 기록기. recorder.log(라운드 수, {"loss": ...})
    log_dir: Path                   # 학습기가 따로 파일을 남기고 싶을 때 쓰는 폴더 (git에 안 올라감)
    # 선행 실행의 최종 체크포인트 폴더. 예: 2단계 실행이면 {"S1-best-s1": Path(...)}
    dependency_checkpoints: Mapping[str, Path] = field(default_factory=dict)
    # 이 실행의 총 학습 라운드 수 (빠른 확인 모드면 [quick] 값). ε 감소 구간처럼
    # "학습의 몇 %"로 정한 일정은 이 값을 기준으로 함 (D-79). 실행기가 항상 채움
    total_rounds: int | None = None


class Trainer(Protocol):
    """학습기 약속. 스펙 4가 구현한다. 가짜 예시는 fake.py의 FakeTrainer."""

    def train(self, num_rounds: int) -> Mapping[str, float]:
        """자기대국 `num_rounds` 라운드만큼 더 학습하고, 로그로 남길 요약 값을 돌려준다.

        돌려준 값은 실행기가 상세 로그(train_log.csv)에 기록한다. 없으면 빈 딕셔너리.
        """
        ...

    def save(self, directory: Path) -> None:
        """이어서 학습하는 데 필요한 모든 것(가중치, 옵티마이저, 버퍼, 난수 상태 ...)을 폴더에 쓴다."""
        ...

    def load(self, directory: Path) -> None:
        """`save`로 쓴 폴더에서 상태를 되살린다."""
        ...

    def agent_factory(self) -> AgentFactory:
        """지금 정책으로 평가받을 에이전트를 만드는 함수를 돌려준다."""
        ...


# 학습기를 만드는 함수 (보통은 학습기 클래스 자체): TrainingContext → Trainer
TrainerFactory = Callable[[TrainingContext], Trainer]


class FinalEvaluationHook(Protocol):
    """2단계 학습기가 `final_evaluation_hook()`으로 주는 최종 평가 훅 (스펙 5, 선택).

    실행기는 최종 평가 때 `observe`를 평가 하네스의 결정 관찰기로 넘기고(D-97), 평가가 끝나면
    `write(결과 폴더)`를 부른다. `result_files`는 훅이 쓰는 파일 이름이다. 훅은 최종 평가마다 새로 만든다.
    최종 체크포인트만 남은 실행을 마무리할 때는 학습기를 만들기 전에 빠진 파일을 확인하도록, 학습기
    클래스가 같은 이름들을 `final_result_files(trainer_options)`(정적 메서드)로도 알려 준다.
    """

    result_files: tuple[str, ...]

    def observe(self, record: Any) -> None:
        ...

    def write(self, directory: Path) -> None:
        ...


@dataclass(frozen=True)
class EvalSummary:
    """평가 상대 하나에 대한 요약. 스펙 2 하네스의 EvaluationMetrics와 같은 값을 담는다."""

    opponent: str
    rounds: int
    mean_score: float
    score_std: float
    win_rate: float
    decision_time_seconds: float


class Evaluator(Protocol):
    """평가기 약속. 실제 구현은 스펙 2 하네스를 부르는 HarnessEvaluator."""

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
        """평가 분배 앞쪽 `num_deals`개 × 좌석 회전으로 상대마다 평가하고,
        `output_dir`에 eval.csv와 eval_deals.csv.gz를 쓴 뒤 상대별 요약을 돌려준다.

        `observer`(스펙 5-1)는 평가 에이전트의 결정마다 결정 기록을 받는다. 실행기는
        학습기가 최종 평가 훅을 줄 때만 넘기므로, 관찰기를 모르는 평가기도 그대로 쓸 수 있다."""
        ...
