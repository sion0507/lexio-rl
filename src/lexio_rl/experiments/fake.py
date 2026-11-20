"""테스트와 빠른 확인 모드에 쓰는 가짜 학습기·가짜 평가기.

스펙 분할표(spec-breakdown.md 스펙 3)의 "가짜 학습을 넣은 빠른 확인 모드"에 해당한다.
실제 학습 알고리즘 없이도 실행기 전체(목록 → 설정 → 학습 → 체크포인트 → 평가 → 결과 파일)가
끝까지 도는지 확인할 수 있다.

- FakeTrainer: 실제로 렉시오 라운드를 무작위로 진행하며 라운드 수만 센다. 신경망은 없다.
  Trainer 약속을 어떻게 구현하는지 보여 주는 예시이기도 하다 (스펙 4가 참고).
- FakeEvaluator: 대국 없이 정해진 규칙으로 만든 가짜 숫자를 eval.csv 형식으로 쓴다.
  스펙 2의 하네스가 없을 때 빠른 확인 모드에서만 자동으로 쓰인다.
  **가짜 숫자이므로 결과 해석에 쓰면 안 된다.** 그래서 빠른 확인 모드 결과는
  git에 안 올라가는 runs/quick/ 아래에 저장된다.
"""

import csv
import gzip
import io
import json
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..environment import LexioEnv
from .interfaces import AgentFactory, EvalSummary, TrainingContext

STATE_FILE = "fake_trainer.json"


class FakeAgent:
    """합법 행동 중 하나를 무작위로 고르는 에이전트 (스펙 2의 Agent 약속을 따름)."""

    name = "FAKE"

    def select_action(self, observation, legal_actions, rng: random.Random):
        return rng.choice(legal_actions)


class FakeTrainer:
    """가짜 학습기: Trainer 약속의 최소 구현 예시."""

    def __init__(self, context: TrainingContext) -> None:
        self.context = context
        # 전역 난수 대신 시드로 만든 자기 난수 생성기를 쓴다 → 같은 시드면 같은 결과
        self.rng = random.Random(context.seed)
        self.rounds_trained = 0
        # 느린 학습을 흉내 낼 때만 씀 (0이면 기다리지 않음)
        self.pretend_rounds_per_second = float(context.options.get("pretend_rounds_per_second", 0))
        # 테스트에서 "중간에 컴퓨터가 꺼진 상황"을 흉내 내려고 쓰는 값
        self.crash_after_rounds = context.options.get("crash_after_rounds")

    def train(self, num_rounds: int) -> Mapping[str, float]:
        env = LexioEnv()
        total_steps = 0
        for _ in range(num_rounds):
            if self.crash_after_rounds is not None and self.rounds_trained >= self.crash_after_rounds:
                raise KeyboardInterrupt("가짜 학습기: 중간에 멈춘 상황을 흉내 냄")
            # 학습 시드 범위(2**64 미만) 안에서 라운드 분배 시드를 뽑는다 (평가 하네스 시드 규칙 #9)
            env.reset(self.context.num_players, seed=self.rng.getrandbits(64))
            while True:
                total_steps += 1
                if env.step(self.rng.choice(env.legal_actions())).done:
                    break
            self.rounds_trained += 1
            if self.pretend_rounds_per_second > 0:
                time.sleep(1 / self.pretend_rounds_per_second)
        # 로그에 남길 요약 값: 라운드당 평균 차례 수
        return {"fake_steps_per_round": total_steps / max(num_rounds, 1)}

    def save(self, directory: Path) -> None:
        # 난수 생성기 상태까지 저장해야 이어서 돌렸을 때 중단 없이 돌린 것과 똑같아진다.
        version, internal, gauss = self.rng.getstate()
        state = {"rounds_trained": self.rounds_trained, "rng": [version, list(internal), gauss]}
        (directory / STATE_FILE).write_text(json.dumps(state), encoding="utf-8")

    def load(self, directory: Path) -> None:
        state = json.loads((directory / STATE_FILE).read_text(encoding="utf-8"))
        self.rounds_trained = state["rounds_trained"]
        version, internal, gauss = state["rng"]
        self.rng.setstate((version, tuple(internal), gauss))

    def agent_factory(self) -> AgentFactory:
        return FakeAgent


class FakeEvaluator:
    """가짜 평가기: 같은 입력이면 항상 같은 가짜 숫자를 하네스와 같은 파일 형식으로 쓴다."""

    def evaluate(
        self,
        agent_factory: AgentFactory,
        opponents: Sequence[str],
        output_dir: Path,
        *,
        num_players: int,
        num_deals: int,
    ) -> list[EvalSummary]:
        agent_name = agent_factory().name
        summaries = []
        deal_rows = []
        for opponent in opponents:
            rng = random.Random(f"fake-eval/{agent_name}/{opponent}/{num_players}/{num_deals}")
            scores = []
            for deal_id in range(num_deals):
                for seat in range(num_players):
                    score = rng.randint(-20, 20)
                    scores.append(score)
                    rank = 1 if score > 0 else 2
                    deal_rows.append((deal_id, seat, agent_name, opponent, score, rank, 1, 0))
            mean = sum(scores) / len(scores)
            std = (sum((s - mean) ** 2 for s in scores) / len(scores)) ** 0.5
            win_rate = sum(s > 0 for s in scores) / len(scores)
            summaries.append(EvalSummary(opponent, len(scores), mean, std, win_rate, 0.0))

        # 스펙 2 하네스와 같은 열 이름으로 쓴다 (합치기 스크립트가 구분 없이 읽을 수 있게).
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "eval.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("agent", "opponent", "rounds", "mean_score", "score_std", "win_rate", "decision_time_seconds"))
            for s in summaries:
                writer.writerow((agent_name, s.opponent, s.rounds, s.mean_score, s.score_std, s.win_rate, s.decision_time_seconds))
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(("deal_id", "seat", "agent", "opponent", "score", "rank", "decision_count", "decision_time_ns"))
        writer.writerows(deal_rows)
        with gzip.GzipFile(output_dir / "eval_deals.csv.gz", "wb", mtime=0) as file:
            file.write(buffer.getvalue().encode("utf-8"))
        return summaries
