"""스펙 3-4: 학습기·평가기 약속, 가짜 학습기, 이름 해석, 스펙 2 하네스 어댑터."""

import csv
import gzip
import random
from pathlib import Path

import pytest

from lexio_rl import LexioEnv
from lexio_rl.experiments.evaluation_adapter import HarnessEvaluator, harness_available
from lexio_rl.experiments.fake import FakeEvaluator, FakeTrainer
from lexio_rl.experiments.interfaces import TrainingContext
from lexio_rl.experiments.recorder import NullRecorder
from lexio_rl.experiments.registry import get_trainer_factory, resolve_opponent


def context(tmp_path: Path, seed: int = 0, **options) -> TrainingContext:
    return TrainingContext(
        run_id="T", seed=seed, num_players=3, device="cpu", options=options,
        recorder=NullRecorder(), log_dir=tmp_path,
    )


def test_fake_trainer_resumes_exactly_like_an_uninterrupted_run(tmp_path: Path) -> None:
    straight = FakeTrainer(context(tmp_path))
    straight.train(6)

    first = FakeTrainer(context(tmp_path))
    first.train(3)
    first.save(tmp_path)
    second = FakeTrainer(context(tmp_path))
    second.load(tmp_path)
    second.train(3)

    assert second.rounds_trained == straight.rounds_trained == 6
    assert second.rng.getstate() == straight.rng.getstate()


def test_fake_agent_follows_the_agent_contract() -> None:
    agent = FakeTrainer(context(Path("."))).agent_factory()()
    env = LexioEnv()
    observation = env.reset(3, seed=1)
    legal = env.legal_actions()
    assert agent.select_action(observation, legal, random.Random(0)) in legal
    assert agent.name == "FAKE"


def test_registry_finds_the_fake_trainer_and_explains_missing_pieces() -> None:
    assert get_trainer_factory("fake") is FakeTrainer
    with pytest.raises(LookupError, match="등록"):
        get_trainer_factory("ppo")
    with pytest.raises(LookupError, match="모릅니다"):
        resolve_opponent("Nobody")


def test_fake_evaluator_writes_the_harness_file_format(tmp_path: Path) -> None:
    summaries = FakeEvaluator().evaluate(
        FakeTrainer(context(tmp_path)).agent_factory(), ["Random", "Smart"], tmp_path,
        num_players=3, num_deals=2,
    )
    assert [s.opponent for s in summaries] == ["Random", "Smart"]
    assert all(s.rounds == 6 for s in summaries)
    with (tmp_path / "eval.csv").open(encoding="utf-8") as file:
        assert next(csv.reader(file)) == [
            "agent", "opponent", "rounds", "mean_score", "score_std", "win_rate", "decision_time_seconds",
        ]
    with gzip.open(tmp_path / "eval_deals.csv.gz", "rt", encoding="utf-8") as file:
        assert len(list(csv.reader(file))) == 1 + 2 * 6


@pytest.mark.skipif(not harness_available(), reason="스펙 2 평가 하네스(9-evaluation-harness)가 아직 main에 없음")
def test_harness_evaluator_calls_the_spec2_harness(tmp_path: Path) -> None:
    summaries = HarnessEvaluator().evaluate(
        FakeTrainer(context(tmp_path)).agent_factory(), ["Random"], tmp_path,
        num_players=3, num_deals=2,
    )
    assert summaries[0].opponent == "Random" and summaries[0].rounds == 6
    assert (tmp_path / "eval.csv").is_file() and (tmp_path / "eval_deals.csv.gz").is_file()


@pytest.mark.skipif(harness_available(), reason="하네스가 있으면 해당 없음")
def test_harness_evaluator_says_what_is_missing(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="9-evaluation-harness"):
        HarnessEvaluator().evaluate(FakeTrainer(context(tmp_path)).agent_factory(), ["Random"], tmp_path, num_players=3, num_deals=1)
