"""Pre-integration tests for same-seat SARSA transitions and targets (Spec 4-3).

These tests require only Spec 1/2; the MC Q model and PyTorch are not needed.
"""

from random import Random

import pytest

from lexio_rl import LexioEnv
from lexio_rl.agents import GreedyAgent
from lexio_rl.td_transitions import (
    RecordedTurn,
    build_sarsa_transitions,
    sarsa_td_target,
)


def test_links_next_own_turn_not_next_global_turn():
    turns = [
        RecordedTurn(0, "seat0-first", "a0", ("a0", "other")),
        RecordedTurn(1, "seat1-first", "a1", ("a1",)),
        RecordedTurn(2, "seat2-first", "a2", ("a2",)),
        RecordedTurn(0, "seat0-second", "a0b", ("a0b", "stronger")),
        RecordedTurn(2, "seat2-second", "a2b", ("a2b",)),
    ]
    transitions = build_sarsa_transitions(turns, [0.25, -0.15, -0.10])

    assert [item.seat for item in transitions] == [0, 1, 2, 0, 2]
    assert transitions[0].next_observation == "seat0-second"
    assert transitions[0].next_action == "a0b"
    assert transitions[0].next_legal_actions == ("a0b", "stronger")
    assert transitions[0].reward == 0
    assert not transitions[0].done

    # Seat 1's last decision terminates for seat 1 even though seat 2
    # takes the final global action.
    assert transitions[1].done
    assert transitions[1].next_observation is None
    assert transitions[1].next_action is None
    assert transitions[1].next_legal_actions == ()
    assert transitions[1].reward == pytest.approx(-0.15)

    assert transitions[2].next_observation == "seat2-second"
    assert transitions[3].done and transitions[3].reward == pytest.approx(0.25)
    assert transitions[4].done and transitions[4].reward == pytest.approx(-0.10)


def test_sarsa_uses_actual_next_action_not_greedy_maximum():
    turns = [
        RecordedTurn(0, "old", "old-action", ("old-action",)),
        RecordedTurn(1, "opponent", "opponent-action", ("opponent-action",)),
        RecordedTurn(0, "next", "exploration-action", ("exploration-action", "greedy-action")),
    ]
    transition = build_sarsa_transitions(turns, [0.5, -0.5])[0]
    # Actual epsilon-greedy selection had Q=-0.3; alternative has Q=+0.8.
    assert transition.next_action == "exploration-action"
    assert sarsa_td_target(transition, next_selected_q=-0.3) == pytest.approx(-0.3)
    assert sarsa_td_target(transition, next_selected_q=-0.3) != pytest.approx(0.8)


def test_final_decision_never_bootstraps():
    turns = [RecordedTurn(0, "final", "play", ("play",))]
    terminal = build_sarsa_transitions(turns, [0.375, -0.125, -0.25])[0]
    assert terminal.done
    assert sarsa_td_target(terminal) == pytest.approx(0.375)
    assert sarsa_td_target(terminal, next_selected_q=999) == pytest.approx(0.375)


def test_nonterminal_requires_finite_selected_next_q():
    turns = [
        RecordedTurn(0, "first", "a", ("a",)),
        RecordedTurn(0, "second", "b", ("b",)),
    ]
    nonterminal = build_sarsa_transitions(turns, [0.0])[0]
    with pytest.raises(ValueError, match="requires a finite"):
        sarsa_td_target(nonterminal)
    with pytest.raises(ValueError, match="requires a finite"):
        sarsa_td_target(nonterminal, float("nan"))


@pytest.mark.parametrize(
    "turns,rewards,pattern",
    [
        ([], [0.0, 0.0], "empty round"),
        ([RecordedTurn(2, "obs", "a", ("a",))], [0.0, 0.0], "Invalid seat"),
        ([RecordedTurn(-1, "obs", "a", ("a",))], [0.0], "Invalid seat"),
        ([RecordedTurn(0, "obs", "a", ())], [0.0], "Missing legal actions"),
        ([RecordedTurn(0, "obs", "a", ("a",))], [], "terminal reward"),
        ([RecordedTurn(0, "obs", "a", ("a",))], [float("inf")], "finite"),
    ],
)
def test_invalid_transition_input_is_rejected(turns, rewards, pattern):
    with pytest.raises(ValueError, match=pattern):
        build_sarsa_transitions(turns, rewards)


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_full_real_lexio_round_links_every_seat_correctly(seed):
    env = LexioEnv()
    observation = env.reset(3, seed=seed)
    agent = GreedyAgent()
    rng = Random(seed)
    chronological = []
    for _ in range(300):
        legal = env.legal_actions()
        action = agent.select_action(observation, legal, rng)
        chronological.append(RecordedTurn(observation.seat, observation, action, tuple(legal)))
        result = env.step(action)
        if result.done:
            break
        assert result.observation is not None
        observation = result.observation
    else:
        pytest.fail("Real Lexio round did not terminate")

    transitions = build_sarsa_transitions(chronological, result.rewards)
    assert len(transitions) == len(chronological)
    for index, transition in enumerate(transitions):
        turn = chronological[index]
        assert transition.seat == turn.seat
        assert transition.observation is turn.observation
        assert transition.action is turn.action
        # The next own turn may occur after one or more opponents act.
        next_own_turn = next(
            (other for other in chronological[index + 1:] if other.seat == turn.seat),
            None,
        )
        if next_own_turn is None:
            assert transition.done
            assert transition.next_observation is None
            assert transition.next_action is None
            assert transition.next_legal_actions == ()
            assert transition.reward == pytest.approx(result.rewards[turn.seat])
            assert sarsa_td_target(transition) == pytest.approx(result.rewards[turn.seat])
        else:
            assert not transition.done
            assert transition.reward == 0.0
            assert transition.next_observation is next_own_turn.observation
            assert transition.next_action is next_own_turn.action
            assert transition.next_legal_actions == next_own_turn.legal_actions
