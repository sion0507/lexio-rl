"""Spec 4-4 Q-learning: legal-max same-seat targets, restart and real Spec 2/3 runs."""
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

torch = pytest.importorskip("torch")

from lexio_rl import LexioEnv
from lexio_rl.agents import GreedyAgent, RandomAgent, SmartAgent
from lexio_rl.evaluation import evaluate
from lexio_rl.td_transitions import TDTransition
from lexio_rl.training.network import encode_action, encode_observation
from lexio_rl.training.q_learning import QLearningAgent, QLearningTrainer
from lexio_rl.training.sarsa import SarsaTrainer
from test_sarsa import context, equal_nested


def next_decision(seed: int = 7):
    """A real same-seat transition: seat's first turn -> its next turn."""
    env = LexioEnv()
    obs = env.reset(3, seed=seed)
    seat = obs.seat
    first = (encode_observation(obs), encode_action(env.legal_actions()[0]))
    outcome = env.step(env.legal_actions()[0])
    while outcome.observation.seat != seat:
        outcome = env.step(env.legal_actions()[-1])
    return first, outcome.observation, env.legal_actions()


def oracle_max(model, observation, actions) -> float:
    """Independent per-state scoring path (score_actions) for the legal maximum."""
    with torch.no_grad():
        return float(model.score_actions(observation, list(actions)).max())


def transition(first, next_obs, next_actions, chosen_index: int, *, done=False, reward=0.0):
    encoded = tuple(encode_action(a) for a in next_actions)
    return TDTransition(
        0, first[0], first[1], reward, done,
        None if done else encode_observation(next_obs),
        None if done else encoded[chosen_index],
        () if done else encoded,
    )


def test_target_is_max_target_q_over_next_legal_actions_not_selected_action(tmp_path):
    trainer = QLearningTrainer(context(tmp_path))
    sarsa = SarsaTrainer(context(tmp_path))
    sarsa.target_model.load_state_dict(trainer.target_model.state_dict())
    first, next_obs, legal = next_decision()
    encoded = [encode_action(a) for a in legal]
    with torch.no_grad():
        scores = trainer.target_model.score_actions(encode_observation(next_obs), encoded)
    assert len(legal) > 1
    worst = int(scores.argmin())  # e.g. an exploratory next action
    row = transition(first, next_obs, legal, worst)

    q_target = trainer._targets([row])
    sarsa_target = sarsa._targets([row])

    assert q_target.item() == pytest.approx(scores.max().item(), abs=1e-5)
    assert sarsa_target.item() == pytest.approx(scores[worst].item(), abs=1e-5)
    assert q_target.item() > sarsa_target.item()
    assert not q_target.requires_grad


def test_target_uses_frozen_target_network_not_online(tmp_path):
    trainer = QLearningTrainer(context(tmp_path))
    first, next_obs, legal = next_decision()
    row = transition(first, next_obs, legal, 0)
    before = trainer._targets([row]).item()
    with torch.no_grad():
        for p in trainer.model.parameters():
            p.add_(1.0)
    assert trainer._targets([row]).item() == pytest.approx(before, abs=0)
    expected = oracle_max(trainer.target_model, encode_observation(next_obs),
                          [encode_action(a) for a in legal])
    assert before == pytest.approx(expected, abs=1e-5)


def test_illegal_actions_never_enter_the_maximum(tmp_path):
    trainer = QLearningTrainer(context(tmp_path))
    first, next_obs, legal = next_decision()
    state = encode_observation(next_obs)
    encoded = [encode_action(a) for a in legal]
    with torch.no_grad():
        scores = trainer.target_model.score_actions(state, encoded)
    best = int(scores.argmax())
    # Only the non-best actions are legal here; the best-scoring one is excluded.
    allowed = [a for i, a in enumerate(legal) if i != best]
    row = transition(first, next_obs, allowed, 0)
    expected = oracle_max(trainer.target_model, state, [encode_action(a) for a in allowed])
    assert trainer._targets([row]).item() == pytest.approx(expected, abs=1e-5)
    assert trainer._targets([row]).item() < scores[best].item()


def test_terminal_transitions_use_final_reward_without_bootstrap(tmp_path):
    trainer = QLearningTrainer(context(tmp_path))
    first, next_obs, legal = next_decision()
    terminal = transition(first, next_obs, legal, 0, done=True, reward=0.375)

    class NeverCalled(torch.nn.Module):
        def forward(self, *args):
            pytest.fail("Terminal transitions must not bootstrap")

        def state_embedding(self, *args):
            pytest.fail("Terminal transitions must not bootstrap")

    trainer.target_model = NeverCalled()
    assert trainer._targets([terminal]).tolist() == [0.375]


def test_mixed_batch_keeps_each_row_maximum_separate(tmp_path):
    """Rows with different legal-action counts must not borrow another row's maximum."""
    trainer = QLearningTrainer(context(tmp_path))
    rows, expected = [], []
    for seed in (3, 7, 11, 19):
        first, next_obs, legal = next_decision(seed)
        subset = legal[: max(1, len(legal) // (1 + seed % 3))]
        rows.append(transition(first, next_obs, subset, 0))
        expected.append(oracle_max(trainer.target_model, encode_observation(next_obs),
                                   [encode_action(a) for a in subset]))
    first, next_obs, legal = next_decision(5)
    rows.insert(2, transition(first, next_obs, legal, 0, done=True, reward=-0.25))
    expected.insert(2, -0.25)
    assert trainer._targets(rows).tolist() == pytest.approx(expected, abs=1e-5)


def test_nonterminal_without_next_legal_actions_is_rejected(tmp_path):
    trainer = QLearningTrainer(context(tmp_path))
    first, next_obs, legal = next_decision()
    row = replace(transition(first, next_obs, legal, 0), next_legal_actions=())
    with pytest.raises(ValueError, match="legal"):
        trainer._targets([row])


def test_real_collection_records_next_same_seat_legal_actions(tmp_path):
    trainer = QLearningTrainer(context(tmp_path, buffer_capacity=1000))
    trainer._play_round()
    rows = list(trainer.buffer)
    assert {x.seat for x in rows} == {0, 1, 2}
    assert sum(x.done for x in rows) == 3
    for row in rows:
        if row.done:
            assert row.next_legal_actions == () and -1 <= row.reward <= 1
        else:
            assert row.reward == 0 and row.next_legal_actions
            assert any(torch.equal(row.next_action, a) for a in row.next_legal_actions)


def test_training_updates_and_syncs_target_on_schedule(tmp_path):
    trainer = QLearningTrainer(context(tmp_path, target_update_interval=2))
    original = {k: v.clone() for k, v in trainer.target_model.state_dict().items()}
    stats = trainer.train(1)
    assert stats["td_optimizer_steps"] == 1 and stats["td_target_syncs"] == 0
    equal_nested(original, trainer.target_model.state_dict())
    trainer.train(1)
    equal_nested(trainer.model.state_dict(), trainer.target_model.state_dict())
    assert trainer.target_syncs == 1
    assert all(not p.requires_grad for p in trainer.target_model.parameters())


def test_checkpoint_resume_is_exact(tmp_path):
    config = context(tmp_path, updates_per_round=2, epsilon_start=0.6, target_update_interval=3)
    continuous = QLearningTrainer(config)
    continuous.train(4)
    continuous.save(tmp_path / "continuous")
    split = QLearningTrainer(config)
    split.train(2)
    split.save(tmp_path / "split")
    restarted = QLearningTrainer(config)
    restarted.load(tmp_path / "split")
    restarted.train(2)
    restarted.save(tmp_path / "restarted")
    snapshots = [torch.load(tmp_path / name / "q_learning.pt", weights_only=True)
                 for name in ("continuous", "restarted")]
    equal_nested(*snapshots)
    assert snapshots[0]["algorithm"] == "q_learning.pt"
    assert snapshots[0]["total_rounds"] == config.total_rounds  # D-79: schedule length is stored
    assert restarted.rounds_trained == 4 and restarted.updates_done == 8
    assert restarted.target_syncs == 2


def test_sarsa_checkpoint_is_not_loaded_as_q_learning(tmp_path):
    sarsa = SarsaTrainer(context(tmp_path))
    sarsa.save(tmp_path)
    (tmp_path / "sarsa.pt").replace(tmp_path / "q_learning.pt")
    with pytest.raises(ValueError, match="algorithm"):
        QLearningTrainer(context(tmp_path)).load(tmp_path)


def test_greedy_agent_is_legal_only_and_deterministic(tmp_path):
    trainer = QLearningTrainer(context(tmp_path))
    env = LexioEnv()
    obs = env.reset(3, seed=4)
    subset = env.legal_actions()[-2:]
    agent = trainer.agent_factory()()
    assert isinstance(agent, QLearningAgent) and agent.name == "Q-learning"
    rng = Random(1)
    state = rng.getstate()
    scores = trainer.model.score_actions(encode_observation(obs), list(map(encode_action, subset)))
    assert agent.select_action(obs, subset, rng) == subset[int(scores.argmax())]
    assert rng.getstate() == state
    assert trainer.agent_factory()() is not agent
    with pytest.raises(ValueError, match="No legal"):
        agent.select_action(obs, [], rng)


def test_nonfinite_scores_are_rejected(tmp_path, monkeypatch):
    trainer = QLearningTrainer(context(tmp_path))
    env = LexioEnv()
    obs = env.reset(3, seed=7)
    monkeypatch.setattr(trainer.model, "score_actions", lambda *a: torch.tensor([float("nan")]))
    with pytest.raises(FloatingPointError, match="Q-learning action scores"):
        QLearningAgent(trainer.model).select_action(obs, env.legal_actions(), Random())


def test_actual_frozen_evaluation_all_opponents(tmp_path):
    trainer = QLearningTrainer(context(tmp_path))
    trainer.train(1)
    metrics = evaluate(trainer.agent_factory(), [RandomAgent, GreedyAgent, SmartAgent],
                       tmp_path / "eval", num_players=3, num_deals=1)
    assert {m.opponent for m in metrics} == {"Random", "Greedy", "Smart"}
    assert all(m.agent == "Q-learning" and m.rounds == 3 for m in metrics)


def test_real_spec3_quick_run_and_checkpoint(repo):
    import runpy

    root = Path(__file__).resolve().parents[1]
    config = (root / "configs/q-learning-smoke.toml").read_text(encoding="utf-8")
    repo.write("configs/q-learning-smoke.toml", config.replace("model_dim = 256", "model_dim = 32"))
    repo.write_runs([("SMOKE-q-learning-smoke-s0", "SMOKE", "q-learning-smoke", 0, "", "")])
    code, _, err = repo.cli("run", "SMOKE-q-learning-smoke-s0", "--quick", "--fresh")
    assert code == 0, err
    quick = repo.root / "runs/quick"
    verify = runpy.run_path(str(root / "scripts/verify_q_learning_smoke.py"))["verify"]
    verify(quick / "SMOKE-q-learning-smoke-s0",
           quick / "checkpoints/SMOKE-q-learning-smoke-s0/final")

