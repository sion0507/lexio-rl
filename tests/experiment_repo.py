"""스펙 3 테스트용 도구: 임시 git 저장소와 가짜 평가 하네스.

- 임시 저장소는 `바탕 화면 (복사본)/lexio rl`처럼 한글·공백·괄호가 든 경로에 만들고 `git init` 후 커밋한다.
  실제 팀원 컴퓨터(OneDrive 바탕 화면)와 같은 조건에서 경로·git 검사가 도는지 확인하기 위함.
- 테스트는 명령줄 진입점 `cli.main([...])`을 호출하고, 종료 코드·출력 메시지·생긴 파일을 확인한다.
- 실행 체계 자체를 빠르게 시험하려고, 스펙 2 하네스와 같은 함수 모양(`evaluate`)을 가진 작은 대역을
  `lexio_rl.evaluation`·`lexio_rl.agents` 이름으로 끼워 넣는다. 대역은 실제로 라운드를 진행한다.
  실제 하네스·동결 Smart와 맞물리는지는 test_spec2_main_integration.py가 대역 없이 확인한다.
"""

import csv
import gzip
import importlib.machinery
import io
import random
import shutil
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

import pytest

from lexio_rl import LexioEnv
from lexio_rl.experiments import cli
from lexio_rl.experiments.fake import FakeTrainer
from lexio_rl.experiments.registry import TRAINERS

OWNER = "이영경"

BASE_CONFIG = """# 공통 설정 파일 (extends로 물려받음)
trainer = "fake"
num_players = 3
total_rounds = 6
eval_interval = 2

[evaluation]
opponents = ["Random", "Smart"]
curve_deals = 1
final_deals = 2

[trainer_options]

[quick]
total_rounds = 2
eval_interval = 1
curve_deals = 1
final_deals = 1
"""

CONFIGS = {
    "tiny-base": BASE_CONFIG,
    "tiny": 'extends = "tiny-base"\n',
    "crash": 'extends = "tiny-base"\ntrainer = "crashing"\n',
    "bot": (
        'extends = "tiny-base"\ntrainer = "rule_bot"\ntotal_rounds = 0\n'
        '[evaluation]\nopponents = ["Random"]\n[trainer_options]\nbot = "Random"\n'
        "[quick]\ntotal_rounds = 0\n"
    ),
}

RUNS = [
    ("A-tiny-s0", "A", "tiny", 0, OWNER, ""),
    ("A-tiny-s1", "A", "tiny", 1, OWNER, ""),
    ("B-tiny-s0", "B", "tiny", 0, OWNER, "A-tiny-s0"),
    ("C-tiny-s0", "C", "tiny", 0, "", ""),
    ("SMOKE-bot-s0", "SMOKE", "bot", 0, OWNER, ""),
    ("CRASH-crash-s0", "CRASH", "crash", 0, OWNER, ""),
]


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True, encoding="utf-8").stdout


class CrashingTrainer(FakeTrainer):
    """정해진 라운드에서 Ctrl+C를 누른 것처럼 멈추는 가짜 학습기 (이어서 돌리기 시험용)."""

    crash_at: int | None = None

    def train(self, num_rounds):
        if CrashingTrainer.crash_at is not None and self.rounds_trained + num_rounds > CrashingTrainer.crash_at:
            super().train(CrashingTrainer.crash_at - self.rounds_trained)
            raise KeyboardInterrupt("시험용 중단")
        return super().train(num_rounds)


class ExperimentRepo:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
        if shutil.which("git") is None:
            pytest.skip("git이 없어 임시 저장소를 만들 수 없음")
        self.capsys = capsys
        self.root = tmp_path / "바탕 화면 (복사본)" / "lexio rl"
        (self.root / "src" / "lexio_rl").mkdir(parents=True)
        (self.root / "src" / "lexio_rl" / ".keep").write_text("", encoding="utf-8")
        self.write("pyproject.toml", "[project]\nname = \"lexio-rl-test\"\n")
        self.write(".gitignore", "runs/\ncheckpoints/\n")
        for name, text in CONFIGS.items():
            self.write(f"configs/{name}.toml", text)
        self.write_runs(RUNS)
        git(self.root, "init", "-q")
        git(self.root, "config", "user.name", "test")
        git(self.root, "config", "user.email", "test@example.com")
        git(self.root, "config", "core.autocrlf", "false")
        self.commit("초기 상태")

        monkeypatch.setenv("LEXIO_ROOT", str(self.root))
        monkeypatch.setenv("LEXIO_OWNER", OWNER)
        monkeypatch.setenv("LEXIO_DEVICE", "cpu")
        monkeypatch.delenv("LEXIO_CHECKPOINT_DIR", raising=False)
        monkeypatch.setitem(TRAINERS, "crashing", CrashingTrainer)
        CrashingTrainer.crash_at = None

    def write(self, relative: str, text: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def write_runs(self, rows) -> None:
        lines = ["run_id,experiment,config,seed,owner,status,depends_on,note"]
        lines += [f"{r},{e},{c},{s},{o},대기,{d}," for r, e, c, s, o, d in rows]
        (self.root / "experiments").mkdir(exist_ok=True)
        (self.root / "experiments" / "runs.csv").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")

    def commit(self, message: str) -> None:
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", message)

    def cli(self, *args: str) -> tuple[int, str, str]:
        """명령줄을 실행하고 (종료 코드, 표준 출력, 표준 오류)를 돌려준다."""
        self.capsys.readouterr()
        try:
            code = cli.main(list(args))
        except SystemExit as exc:          # argparse가 인자 오류로 끝낸 경우
            code = int(exc.code or 0)
        captured = self.capsys.readouterr()
        return code, captured.out, captured.err

    def result(self, run_id: str) -> Path:
        return self.root / "results" / run_id

    def checkpoints(self, run_id: str) -> Path:
        return self.root / "checkpoints" / run_id


# ---------------------------------------------------------------- 평가 하네스 대역


@dataclass(frozen=True)
class _Metrics:
    agent: str
    opponent: str
    rounds: int
    mean_score: float
    score_std: float
    win_rate: float
    decision_time_seconds: float


class _RandomAgent:
    name = "Random"

    def select_action(self, observation, legal_actions, rng):
        return rng.choice(legal_actions)


class _SmartAgent(_RandomAgent):
    name = "Smart"

    def select_action(self, observation, legal_actions, rng):
        return legal_actions[0]    # 가장 약한 행동부터 (시험용 규칙)


def _stub_evaluate(agent_factory, opponent_factories, output_dir, *, num_players, num_deals):
    """스펙 2 `lexio_rl.evaluation.evaluate`와 같은 모양의 대역. 고정 분배·좌석 회전으로 실제 라운드를 진행한다."""
    metrics, deal_rows = [], []
    for opponent_factory in opponent_factories:
        scores, ranks = [], []
        for deal in range(num_deals):
            for rotation in range(num_players):
                agents = [agent_factory() if seat == rotation else opponent_factory() for seat in range(num_players)]
                rngs = [random.Random(f"{deal}/{rotation}/{seat}") for seat in range(num_players)]
                env = LexioEnv()
                observation = env.reset(num_players, seed=(1 << 256) + deal)
                while True:
                    result = env.step(agents[observation.seat].select_action(observation, env.legal_actions(), rngs[observation.seat]))
                    if result.done:
                        score = result.scores[rotation]
                        rank = 1 + sum(other > score for other in result.scores)
                        scores.append(score)
                        ranks.append(rank)
                        deal_rows.append((deal, rotation, agents[rotation].name, agents[(rotation + 1) % num_players].name, score, rank, 1, 0))
                        break
                    observation = result.observation
        metrics.append(_Metrics(
            agent_factory().name, opponent_factory().name, len(scores), mean(scores), pstdev(scores),
            sum(r == 1 for r in ranks) / len(ranks), 0.0,
        ))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "eval.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("agent", "opponent", "rounds", "mean_score", "score_std", "win_rate", "decision_time_seconds"))
        for m in metrics:
            writer.writerow((m.agent, m.opponent, m.rounds, m.mean_score, m.score_std, m.win_rate, m.decision_time_seconds))
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("deal_id", "seat", "agent", "opponent", "score", "rank", "decision_count", "decision_time_ns"))
    writer.writerows(deal_rows)
    with gzip.GzipFile(output_dir / "eval_deals.csv.gz", "wb", mtime=0) as file:
        file.write(buffer.getvalue().encode("utf-8"))
    return tuple(metrics)


def install_stub_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    """`lexio_rl.evaluation`과 `lexio_rl.agents` 자리에 대역 모듈을 끼워 넣는다."""
    evaluation = types.ModuleType("lexio_rl.evaluation")
    evaluation.__spec__ = importlib.machinery.ModuleSpec("lexio_rl.evaluation", None)
    evaluation.evaluate = _stub_evaluate
    agents = types.ModuleType("lexio_rl.agents")
    agents.__spec__ = importlib.machinery.ModuleSpec("lexio_rl.agents", None)
    agents.RandomAgent = _RandomAgent
    agents.SmartAgent = _SmartAgent
    monkeypatch.setitem(sys.modules, "lexio_rl.evaluation", evaluation)
    monkeypatch.setitem(sys.modules, "lexio_rl.agents", agents)


def hide_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    """하네스가 없는 상황을 만든다 (하네스가 main에 있어도 '없을 때' 동작을 시험할 수 있게)."""
    monkeypatch.setattr("lexio_rl.experiments.runner.harness_available", lambda: False)
    monkeypatch.setattr("lexio_rl.experiments.evaluation_adapter.harness_available", lambda: False)
