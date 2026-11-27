"""Real SARSA collection, bootstrap, restart and frozen Spec 2 integration."""
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

torch = pytest.importorskip("torch")

from lexio_rl import LexioEnv
from lexio_rl.agents import RandomAgent, GreedyAgent, SmartAgent
from lexio_rl.evaluation import evaluate
from lexio_rl.td_transitions import TDTransition
from lexio_rl.training.network import encode_action, encode_observation
from lexio_rl.training.sarsa import SarsaAgent, SarsaTrainer
from test_mc_q import small_context


def context(path, **options):
    base = small_context(path, seed=17)
    return replace(base, options={**base.options, "target_update_interval": 3, **options})


def equal_nested(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal_nested(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal_nested(a, b)
    else:
        assert left == right


def test_real_collection_preserves_same_seat_actual_actions_and_rewards(tmp_path, monkeypatch):
    """Independent raw rollout oracle checks every encoded replay field."""
    import lexio_rl.training.td as td

    class TracedEnv(LexioEnv):
        turns = []
        rewards = None

        def step(self, action):
            obs = self.observe()
            self.turns.append((obs.seat, obs, action, tuple(self.legal_actions())))
            result = super().step(action)
            if result.done:
                TracedEnv.rewards = result.rewards
            return result

    monkeypatch.setattr(td, "LexioEnv", TracedEnv)
    trainer = SarsaTrainer(context(tmp_path, buffer_capacity=1000, epsilon_end=1.0))
    assert trainer._play_round() == len(TracedEnv.turns)
    assert {x.seat for x in trainer.buffer} == {0, 1, 2}
    terminal_seats = []
    for i, (transition, turn) in enumerate(zip(trainer.buffer, TracedEnv.turns)):
        seat, obs, action, _ = turn
        equal_nested(transition.observation, encode_observation(obs))
        equal_nested(transition.action, encode_action(action))
        future = next((t for t in TracedEnv.turns[i + 1:] if t[0] == seat), None)
        if future:
            assert not transition.done and transition.reward == 0
            equal_nested(transition.next_observation, encode_observation(future[1]))
            equal_nested(transition.next_action, encode_action(future[2]))
            equal_nested(transition.next_legal_actions, tuple(map(encode_action, future[3])))
        else:
            terminal_seats.append(seat)
            assert transition.done
            assert transition.next_observation is transition.next_action is None
            assert transition.reward == TracedEnv.rewards[seat]  # Already R/384.
    assert sorted(terminal_seats) == [0, 1, 2]
    assert any(s != TracedEnv.turns[-1][0] for s in terminal_seats)


def test_selected_exploration_target_differs_from_q_learning_and_online(tmp_path):
    trainer = SarsaTrainer(context(tmp_path))

    class ActionValue(torch.nn.Module):
        def __init__(self, offset):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.tensor(float(offset)))

        def forward(self, states, actions):
            return torch.stack(actions).flatten() + self.offset

    # An exploratory action with Q=-.3 is recorded despite the .8 alternative.
    selected, greedy = torch.tensor([-0.3]), torch.tensor([0.8])
    state = (torch.tensor([1]), torch.zeros(381))
    trainer.target_model = ActionValue(0)
    trainer.model = ActionValue(10)
    row = TDTransition(0, state, selected, 0., False, state, selected, (selected, greedy))
    terminal = replace(row, done=True, reward=0.375, next_observation=None, next_action=None)
    targets = trainer._targets([row, terminal])
    assert targets.tolist() == pytest.approx([-0.3, 0.375])
    q_learning = trainer.target_model([state, state], [selected, greedy]).max()
    assert targets[0] != q_learning
    assert targets[0] != trainer.model([state], [selected])[0]
    assert not targets.requires_grad
    assert trainer.target_model.offset.grad is None

    class NeverCalled(torch.nn.Module):
        def forward(self, *args):
            pytest.fail("Terminal transitions must not bootstrap")

    trainer.target_model = NeverCalled()
    assert trainer._targets([terminal]).item() == 0.375


def test_target_sync_is_after_optimizer_steps_and_detached(tmp_path):
    trainer = SarsaTrainer(context(tmp_path, target_update_interval=2))
    original = {k: v.clone() for k, v in trainer.target_model.state_dict().items()}
    assert all(p.data_ptr() != q.data_ptr() for p, q in
               zip(trainer.model.parameters(), trainer.target_model.parameters()))
    trainer.train(1)
    equal_nested(original, trainer.target_model.state_dict())
    assert trainer.target_syncs == 0 and trainer.updates_done == 1
    assert any(not torch.equal(v, original[k]) for k, v in trainer.model.state_dict().items())
    assert all(p.grad is None and not p.requires_grad for p in trainer.target_model.parameters())
    trainer.train(1)
    equal_nested(trainer.model.state_dict(), trainer.target_model.state_dict())
    assert trainer.target_syncs == 1 and trainer.updates_done == 2
    trainer.train(1)
    assert trainer.target_syncs == 1 and trainer.updates_done == 3


def test_fifo_and_sampling_follow_mc_q_convention(tmp_path):
    full = SarsaTrainer(context(tmp_path, buffer_capacity=1000))
    full._play_round()
    expected = list(full.buffer)[-5:]
    bounded = SarsaTrainer(context(tmp_path, buffer_capacity=5, batch_size=4))
    bounded._play_round()
    assert len(bounded.buffer) == bounded.capacity == 5
    for a, b in zip(expected, bounded.buffer):
        equal_nested((a.seat, a.observation, a.action), (b.seat, b.observation, b.action))
    before = list(bounded.buffer)
    expected_rng = Random()
    expected_rng.setstate(bounded.rng.getstate())
    expected_rng.sample(list(bounded.buffer), 4)
    bounded._update()
    assert bounded.rng.getstate() == expected_rng.getstate()
    assert all(a is b for a, b in zip(before, bounded.buffer))


def test_checkpoint_resume_is_exact_including_optimizer_fifo_rng_and_behavior(tmp_path):
    config = context(tmp_path, updates_per_round=2, epsilon_start=0.6, target_update_interval=3)
    continuous = SarsaTrainer(config)
    continuous.train(4)
    continuous.save(tmp_path / "continuous")
    split = SarsaTrainer(config)
    split.train(2)
    split.save(tmp_path / "split")
    restarted = SarsaTrainer(config)
    restarted.load(tmp_path / "split")
    restarted.train(2)
    restarted.save(tmp_path / "restarted")
    snapshots = [torch.load(tmp_path / name / "sarsa.pt", weights_only=True)
                 for name in ("continuous", "restarted")]
    equal_nested(*snapshots)  # Bitwise equality; no numerical tolerance needed on CPU.
    assert restarted.rounds_trained == 4 and restarted.updates_done == 8
    assert restarted.target_syncs == 2 and restarted.epsilon == continuous.epsilon
    env = LexioEnv()
    obs = env.reset(3, seed=19)
    actions = env.legal_actions()
    # Trainers choose from the input encoded once at collection (D-99).
    state = encode_observation(obs)
    assert restarted._training_action(state, actions) == continuous._training_action(state, actions)
    assert restarted.rng.getstate() == continuous.rng.getstate()
    assert restarted.agent_factory()().select_action(obs, actions, Random(1)) == \
        continuous.agent_factory()().select_action(obs, actions, Random(2))


def test_greedy_legal_only_and_no_evaluation_rng_consumption(tmp_path):
    trainer = SarsaTrainer(context(tmp_path))
    env = LexioEnv()
    obs = env.reset(3, seed=4)
    legal = env.legal_actions()
    subset = legal[-2:]
    agent = trainer.agent_factory()()
    rng = Random(1)
    state = rng.getstate()
    scores = trainer.model.score_actions(encode_observation(obs), list(map(encode_action, subset)))
    for _ in range(5):
        assert agent.select_action(obs, subset, rng) == subset[int(scores.argmax())]
    assert rng.getstate() == state
    assert trainer.agent_factory()() is not agent
    with pytest.raises(ValueError, match="No legal"):
        agent.select_action(obs, [], rng)


def test_actual_frozen_evaluation_all_opponents(tmp_path):
    trainer = SarsaTrainer(context(tmp_path))
    trainer.train(1)
    metrics = evaluate(trainer.agent_factory(), [RandomAgent, GreedyAgent, SmartAgent],
                       tmp_path / "eval", num_players=3, num_deals=1)
    assert {m.opponent for m in metrics} == {"Random", "Greedy", "Smart"}
    assert all(m.rounds == 3 for m in metrics)


def test_checkpoint_schema_and_config_rejected(tmp_path):
    trainer = SarsaTrainer(context(tmp_path))
    trainer.save(tmp_path)
    with pytest.raises(ValueError, match="configuration"):
        SarsaTrainer(context(tmp_path, target_update_interval=2)).load(tmp_path)
    snapshot = torch.load(tmp_path / "sarsa.pt", weights_only=True)
    snapshot["version"] = 99
    torch.save(snapshot, tmp_path / "sarsa.pt")
    with pytest.raises(ValueError, match="schema"):
        trainer.load(tmp_path)


@pytest.mark.parametrize("new_length", [5, 20])
def test_checkpoint_rejects_changed_total_rounds_before_restoring_state(tmp_path, new_length):
    trainer = SarsaTrainer(context(tmp_path))
    trainer.train(1)
    trainer.save(tmp_path)
    snapshot = torch.load(tmp_path / "sarsa.pt", weights_only=True)
    assert snapshot["version"] == 2 and snapshot["total_rounds"] == 10
    restarted = SarsaTrainer(replace(context(tmp_path), total_rounds=new_length))
    initial_weights = {k: v.clone() for k, v in restarted.model.state_dict().items()}
    initial_rng = restarted.rng.getstate()
    with pytest.raises(ValueError, match="total_rounds.*epsilon schedule"):
        restarted.load(tmp_path)
    equal_nested(initial_weights, restarted.model.state_dict())
    assert restarted.rng.getstate() == initial_rng
    assert restarted.rounds_trained == restarted.updates_done == restarted.target_syncs == 0


def test_legacy_checkpoint_without_schedule_length_is_rejected(tmp_path):
    trainer = SarsaTrainer(context(tmp_path))
    trainer.save(tmp_path)
    snapshot = torch.load(tmp_path / "sarsa.pt", weights_only=True)
    snapshot["version"] = 1
    del snapshot["total_rounds"]
    torch.save(snapshot, tmp_path / "sarsa.pt")
    with pytest.raises(ValueError, match="schema"):
        trainer.load(tmp_path)


@pytest.mark.parametrize("total_rounds", [2, 10])
@pytest.mark.parametrize("decay_fraction", [0.3, 0.6])
def test_epsilon_uses_actual_run_length_and_clamps(tmp_path, total_rounds, decay_fraction):
    trainer = SarsaTrainer(replace(context(tmp_path, decay_fraction=decay_fraction),
                                  total_rounds=total_rounds))
    for rounds in range(total_rounds + 2):
        trainer.rounds_trained = rounds
        fraction = min(1., rounds / (total_rounds * decay_fraction))
        assert trainer.epsilon == pytest.approx(1. + fraction * (0.05 - 1.))
    assert trainer.epsilon == pytest.approx(0.05)


def test_sarsa_rejects_obsolete_planned_rounds(tmp_path):
    with pytest.raises(ValueError, match="planned_rounds is not a trainer option"):
        SarsaTrainer(context(tmp_path, planned_rounds=100))


def test_hidden_opponent_hands_do_not_change_scores(tmp_path):
    env = LexioEnv()
    obs = env.reset(3, seed=7)
    hands = list(env.true_hands())
    opponents = [s for s in range(3) if s != obs.seat]
    a, b = opponents
    hands[a], hands[b] = hands[b], hands[a]
    other_env = LexioEnv()
    other = other_env.reset(3, hands=hands)
    assert other.seat == obs.seat
    equal_nested(encode_observation(obs), encode_observation(other))
    trainer = SarsaTrainer(context(tmp_path))
    actions = list(map(encode_action, env.legal_actions()))
    assert torch.equal(trainer.model.score_actions(encode_observation(obs), actions),
                       trainer.model.score_actions(encode_observation(other), actions))


def test_real_spec3_quick_run_and_checkpoint(repo):
    import runpy

    root = Path(__file__).resolve().parents[1]
    # Use the actual config and actual harness; shrink only the shared model for this unit test.
    config = (root / "configs/sarsa-smoke.toml").read_text(encoding="utf-8")
    repo.write("configs/sarsa-smoke.toml", config.replace("model_dim = 256", "model_dim = 32"))
    repo.write_runs([("SMOKE-sarsa-smoke-s0", "SMOKE", "sarsa-smoke", 0, "rjqhd123", "")])
    code, _, err = repo.cli("run", "SMOKE-sarsa-smoke-s0", "--quick", "--fresh")
    assert code == 0, err
    quick = repo.root / "runs/quick"
    verify = runpy.run_path(str(root / "scripts/verify_sarsa_smoke.py"))["verify"]
    verify(quick / "SMOKE-sarsa-smoke-s0", quick / "checkpoints/SMOKE-sarsa-smoke-s0/final")


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_target_interval(tmp_path, value):
    with pytest.raises(ValueError, match="positive"):
        SarsaTrainer(context(tmp_path, target_update_interval=value))


def test_nonfinite_scores_and_targets_are_rejected(tmp_path, monkeypatch):
    trainer = SarsaTrainer(context(tmp_path))
    env = LexioEnv()
    obs = env.reset(3, seed=7)
    monkeypatch.setattr(trainer.model, "score_actions", lambda *a: torch.tensor([float("nan")]))
    with pytest.raises(FloatingPointError, match="scores"):
        SarsaAgent(trainer.model).select_action(obs, env.legal_actions(), Random())
    trainer._play_round()  # First round is fully exploratory.
    monkeypatch.setattr(trainer, "_targets", lambda batch: torch.full((len(batch),), float("inf")))
    with pytest.raises(FloatingPointError, match="not finite"):
        trainer._update()


def test_spec3_run_id_recovers_sarsa_after_interruption(repo, monkeypatch):
    """Real runner -> latest checkpoint -> restart must match uninterrupted SARSA.

    Unlike the trainer-only resume test, this exercises the experiment run ID,
    checkpoint store, runner metadata, retained learning curve and real harness.
    It does not use a fake evaluator or alter the official results namespace.
    """
    import csv
    import json

    from lexio_rl.experiments.registry import TRAINERS
    from lexio_rl.training.sarsa import SarsaTrainer

    root = Path(__file__).resolve().parents[1]
    config = (root / "configs/sarsa-smoke.toml").read_text(encoding="utf-8")
    # Preserve the production runner and genuine frozen Smart evaluation while
    # keeping the integration test inexpensive (4 rounds, 32-dim common scorer).
    config = config.replace("model_dim = 256", "model_dim = 32")
    config = config.replace(
        "[quick]\ntotal_rounds = 2\neval_interval = 1",
        "[quick]\ntotal_rounds = 4\neval_interval = 2",
    )
    assert "[quick]\ntotal_rounds = 4\neval_interval = 2" in config
    for config_name in ("sarsa-continuous-smoke", "sarsa-resumed-smoke"):
        repo.write(f"configs/{config_name}.toml", config)

    full_id = "SMOKE-sarsa-continuous-smoke-s17"
    resume_id = "SMOKE-sarsa-resumed-smoke-s17"
    repo.write_runs([
        (full_id, "SMOKE", "sarsa-continuous-smoke", 17, "rjqhd123", ""),
        (resume_id, "SMOKE", "sarsa-resumed-smoke", 17, "rjqhd123", ""),
    ])

    code, _, err = repo.cli("run", full_id, "--quick", "--fresh")
    assert code == 0, err

    class InterruptAfterFirstCheckpoint(SarsaTrainer):
        def train(self, num_rounds):
            if self.rounds_trained == 2:
                raise KeyboardInterrupt("Simulated termination after latest checkpoint")
            return super().train(num_rounds)

    # The crash is injected before the second chunk; the first chunk has
    # already been saved by the actual CheckpointStore.
    monkeypatch.setitem(TRAINERS, "sarsa", InterruptAfterFirstCheckpoint)
    code, _, _ = repo.cli("run", resume_id, "--quick", "--fresh")
    assert code == 130
    quick = repo.root / "runs" / "quick"
    interrupted_meta = json.loads((quick / resume_id / "meta.json").read_text(encoding="utf-8"))
    assert interrupted_meta["status"] == "interrupted"
    resume_checkpoints = quick / "checkpoints" / resume_id
    latest_progress = json.loads(
        (resume_checkpoints / "latest" / "progress.json").read_text(encoding="utf-8")
    )
    assert latest_progress["rounds_done"] == 2
    assert (resume_checkpoints / "latest" / "sarsa.pt").is_file()
    latest_snapshot = torch.load(resume_checkpoints / "latest" / "sarsa.pt", weights_only=True)
    assert latest_snapshot["total_rounds"] == interrupted_meta["config"]["total_rounds"] == 4
    assert "planned_rounds" not in latest_snapshot["options"]
    assert not (resume_checkpoints / "final").exists()

    # Resume with the actual registered SARSA trainer, not the throwing subclass.
    monkeypatch.setitem(TRAINERS, "sarsa", SarsaTrainer)
    code, output, err = repo.cli("run", resume_id, "--quick")
    assert code == 0, err
    assert "중간 체크포인트에서 이어서" in output
    resumed_meta = json.loads((quick / resume_id / "meta.json").read_text(encoding="utf-8"))
    assert resumed_meta["status"] == "finished"
    assert resumed_meta["evaluator"] == "harness"
    assert resumed_meta["rounds_done"] == 4
    assert any(entry["rounds"] == 2 for entry in resumed_meta["resumed"])

    # The actual runner must recover all SARSA state, not merely finish.
    snapshots = [
        torch.load(quick / "checkpoints" / run_id / "final" / "sarsa.pt", weights_only=True)
        for run_id in (full_id, resume_id)
    ]
    equal_nested(*snapshots)
    assert snapshots[1]["rounds_trained"] == 4
    assert snapshots[1]["total_rounds"] == 4
    assert snapshots[1]["updates_done"] == 4
    assert snapshots[1]["target_syncs"] == 2

    def csv_rows(run_id, filename):
        with (quick / run_id / filename).open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    assert csv_rows(full_id, "curve.csv") == csv_rows(resume_id, "curve.csv")
    assert {int(row["rounds"]) for row in csv_rows(resume_id, "curve.csv")} == {0, 2, 4}
    for left, right in zip(
        csv_rows(full_id, "eval.csv"), csv_rows(resume_id, "eval.csv"), strict=True
    ):
        # Wall-clock decision times are not a deterministic performance metric.
        assert {k: v for k, v in left.items() if "time" not in k} == {
            k: v for k, v in right.items() if "time" not in k
        }
