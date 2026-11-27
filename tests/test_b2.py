"""Spec 5-4 (#44): B2 classifier constraints, concurrent training, warmup and belief.csv."""
import csv

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lexio_rl import LexioEnv
from lexio_rl.agents import RandomAgent, SmartAgent
from lexio_rl.belief import B1_DIM, b1_features, unseen_tiles
from lexio_rl.evaluation import evaluate
from lexio_rl.training.b2 import (
    B2_DIM,
    BeliefClassifier,
    ClassifierInput,
    b2_extra_features,
    classifier_loss,
    expected_counts,
    owner_probabilities,
)
from lexio_rl.training.mc_q import MonteCarloQTrainer
from lexio_rl.training.network import PUBLIC_DIM
from test_belief import scenario_a
from test_belief_training import TRAINERS, make


def scenario_inputs(num_players=3):
    env = scenario_a() if num_players == 3 else LexioEnv()
    if num_players != 3:
        env.reset(num_players, seed=2)
    observation = env.observe()
    return env, observation, ClassifierInput.build(observation, env.public_history())


@pytest.mark.parametrize("players", [3, 4])
def test_random_classifier_respects_masks_and_sums(players):
    torch.manual_seed(players)
    env, observation, sample = scenario_inputs(players)
    classifier = BeliefClassifier()
    with torch.no_grad():
        # Large random logits: the constraints hold for any weights.
        for layer in classifier.net:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.normal_(0, 3)
        logits = classifier(sample.inputs[None])
    assert logits.shape == (1, 60, 4)
    probabilities = owner_probabilities(logits, sample.unseen[None], sample.seats[None])[0]
    u = torch.from_numpy(unseen_tiles(observation).astype(bool))
    opponents = players - 1
    assert (probabilities[~u] == 0).all()                       # tiles outside U
    assert (probabilities[:, opponents:] == 0).all()            # missing seats
    assert torch.allclose(probabilities[u].sum(-1), torch.ones(int(u.sum())))
    counts = expected_counts(probabilities[None])[0]
    by_number = probabilities.view(15, 4, 4).sum(1).T
    assert torch.allclose(counts, by_number)
    extra = b2_extra_features(probabilities[None])[0]
    assert extra.shape == (300,)
    assert torch.equal(extra[:240].view(4, 60), probabilities.T)
    assert torch.allclose(extra[240:].view(4, 15), counts)


def test_classifier_input_is_hand_public_and_b1():
    env, observation, sample = scenario_inputs()
    assert sample.inputs.shape == (60 + PUBLIC_DIM + B1_DIM,) == (542,)
    assert torch.equal(sample.inputs[:60], torch.from_numpy(observation.hand.astype(np.float32)))
    assert torch.equal(sample.b1, torch.from_numpy(b1_features(observation, env.public_history())))
    assert torch.equal(sample.inputs[-B1_DIM:], sample.b1)


def test_loss_is_mean_cross_entropy_over_unseen_tiles():
    env, observation, sample = scenario_inputs()
    logits = torch.zeros(1, 60, 4)
    logits[0, :, 0] = np.log(3.0)                               # p = 3/4 on slot 0, 1/4 on slot 1
    from lexio_rl.belief import true_owners
    owners = torch.from_numpy(true_owners(observation, env.true_hands()))[None]
    loss = classifier_loss(logits, sample.unseen[None], sample.seats[None], owners)
    assert loss.item() == pytest.approx(-(10 * np.log(0.75) + 9 * np.log(0.25)) / 19, rel=1e-6)


@pytest.mark.parametrize("cls", TRAINERS, ids=lambda c: c.__name__)
def test_b2_policy_input_is_401_and_stop_gradient(tmp_path, cls):
    trainer = make(cls, tmp_path, "b2")
    assert trainer.model.public_mlp[0].in_features == PUBLIC_DIM + B2_DIM == PUBLIC_DIM + 401
    agent = trainer.agent_factory()()
    assert agent.name.endswith("-B2") and agent.wants_public_history is True
    assert not getattr(agent, "privileged", False)
    trainer.train(2)
    # A policy update never reaches the classifier: its gradients stay empty.
    trainer.b2.optimizer.zero_grad(set_to_none=True)
    trainer._update()
    assert all(p.grad is None for p in trainer.b2.classifier.parameters())
    assert trainer.b2.updates == trainer.updates_done - 1     # one classifier step per policy step


@pytest.mark.parametrize("cls", TRAINERS, ids=lambda c: c.__name__)
def test_b2_collects_every_seat_and_stores_inputs_as_seen(tmp_path, cls):
    trainer = make(cls, tmp_path, "b2", buffer_capacity=4096, belief_buffer_capacity=4096)
    decisions = trainer._play_round()
    assert len(trainer.b2.buffer) == decisions
    stored = [item.public if cls is MonteCarloQTrainer else item.observation[1] for item in trainer.buffer]
    assert all(v.numel() == PUBLIC_DIM + B2_DIM for v in stored)
    # Active from round 0 without warmup: owner rows of U sum to 1 within each stored input.
    owner_blocks = [v[PUBLIC_DIM + B1_DIM:PUBLIC_DIM + B1_DIM + 240].view(4, 60) for v in stored]
    assert all(block.sum() > 0 for block in owner_blocks)


def test_warmup_zeroes_the_classifier_part_and_counts_toward_rounds(tmp_path):
    trainer = make(MonteCarloQTrainer, tmp_path, "b2", belief_warmup_rounds=1,
                   buffer_capacity=4096, belief_buffer_capacity=4096)
    first = trainer._play_round()
    trainer.rounds_trained += 1
    second = trainer._play_round()
    stored = [item.public for item in trainer.buffer]
    assert len(stored) == first + second
    extra = [v[PUBLIC_DIM + B1_DIM:] for v in stored]
    # MC Q appends each round's decisions after the previous round's.
    assert all((e == 0).all() for e in extra[:first]) and all(e.abs().sum() > 0 for e in extra[first:])
    assert all(v[PUBLIC_DIM:PUBLIC_DIM + B1_DIM].abs().sum() > 0 for v in stored[:first])  # B1 part stays
    assert len(trainer.b2.buffer) == first + second           # the classifier learns during warmup


def test_warmup_rounds_are_part_of_total_rounds(tmp_path):
    trainer = make(MonteCarloQTrainer, tmp_path, "b2", belief_warmup_rounds=2)
    stats = trainer.train(3)
    assert trainer.rounds_trained == 3 == trainer.total_rounds - 7     # small_context: total_rounds 10
    assert stats["b2_classifier_updates"] == stats["mc_q_updates"] > 0


@pytest.mark.parametrize("cls", TRAINERS, ids=lambda c: c.__name__)
def test_b2_resume_is_exact_including_classifier(tmp_path, cls):
    from test_mc_q_run_id import equal_nested

    continuous = make(cls, tmp_path, "b2", belief_warmup_rounds=1)
    continuous.train(3)
    continuous.save(tmp_path / "continuous")
    split = make(cls, tmp_path, "b2", belief_warmup_rounds=1)
    split.train(1)
    split.save(tmp_path / "split")
    resumed = make(cls, tmp_path, "b2", belief_warmup_rounds=1)
    resumed.load(tmp_path / "split")
    resumed.train(2)
    resumed.save(tmp_path / "resumed")
    name = next(p.name for p in (tmp_path / "continuous").iterdir())
    snapshots = [torch.load(tmp_path / folder / name, weights_only=True) for folder in ("continuous", "resumed")]
    equal_nested(*snapshots)
    assert snapshots[0]["b2"]["updates"] > 0


def test_curve_accuracy_is_mean_tile_log_likelihood_since_last_point(tmp_path):
    trainer = make(MonteCarloQTrainer, tmp_path, "b2")
    assert trainer.belief_accuracy() is None
    trainer.train(1)
    value = trainer.belief_accuracy()
    assert value is not None and value < 0
    assert trainer.belief_accuracy() is None          # reset after each curve point
    b1 = make(MonteCarloQTrainer, tmp_path, "b1")
    b1.train(1)
    assert b1.belief_accuracy() < 0
    assert make(MonteCarloQTrainer, tmp_path).belief_accuracy() is None


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


@pytest.mark.parametrize("level,sources", [("b1", ["b1_baseline"]), ("b2", ["b1_baseline", "b2_classifier"])])
def test_final_hook_writes_belief_csv_for_smart_and_selfplay(tmp_path, level, sources):
    trainer = make(MonteCarloQTrainer, tmp_path, level, belief_selfplay_deals=2)
    trainer.train(1)
    hook = trainer.final_evaluation_hook()
    assert hook.result_files == ("phase.csv", "belief.csv")
    smart_decisions = []

    def observer(record):
        if record.opponent == "Smart":
            smart_decisions.append(record)
        hook.observe(record)

    evaluate(trainer.agent_factory(), [RandomAgent, SmartAgent], tmp_path / "eval", num_deals=1, observer=observer)
    hook.write(tmp_path / "eval")
    rows = read_rows(tmp_path / "eval" / "belief.csv")
    assert len(rows) == 2 * len(sources) * 41
    assert sorted({r["source"] for r in rows}) == sorted(sources)
    for source in sources:
        smart = next(r for r in rows if (r["context"], r["source"], r["situation"]) == ("smart", source, "all"))
        selfplay = next(r for r in rows if (r["context"], r["source"], r["situation"]) == ("selfplay", source, "all"))
        assert int(smart["decisions"]) == len(smart_decisions)
        assert int(selfplay["decisions"]) > 0 and float(selfplay["tile_log_likelihood"]) < 0
    # Smart rows of the baseline match the definition on the observed records.
    from lexio_rl.belief import baseline_owner_probabilities, belief_accuracy
    smart = next(r for r in rows if (r["context"], r["source"], r["situation"]) == ("smart", "b1_baseline", "all"))
    values = [belief_accuracy(baseline_owner_probabilities(r.observation), r.observation, r.true_hands)
              for r in smart_decisions]
    assert float(smart["tile_log_likelihood"]) == pytest.approx(np.mean([v[0] for v in values]))
    assert float(smart["count_error"]) == pytest.approx(np.mean([v[1] for v in values]))


def test_oracle_hook_has_no_belief_csv(tmp_path):
    assert make(MonteCarloQTrainer, tmp_path, "oracle").final_evaluation_hook().result_files == ("phase.csv",)


@pytest.mark.parametrize("level", [None, "b1", "b2", "oracle"])
def test_static_result_files_match_the_hook(tmp_path, level):
    trainer = make(MonteCarloQTrainer, tmp_path, level)
    hook = trainer.final_evaluation_hook()
    assert MonteCarloQTrainer.final_result_files(trainer.context.options) == (
        () if hook is None else hook.result_files)
