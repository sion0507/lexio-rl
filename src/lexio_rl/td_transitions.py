"""Build same-seat TD transitions for SARSA without depending on a neural network.

A Lexio round advances through *other players'* turns. The next SARSA
observation/action is the acting seat's next decision, not the next global
environment step. All seats receive their own terminal reward even if another
seat ended the round. See docs/spec/04-training.md, section 4 (D-20, D-58).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Generic, TypeVar

ObservationT = TypeVar("ObservationT")
ActionT = TypeVar("ActionT")


@dataclass(frozen=True, slots=True)
class RecordedTurn(Generic[ObservationT, ActionT]):
    """One chronological self-play decision, before applying the action.

    Encoded or raw observations/actions are both accepted; the future shared
    network determines how these objects are represented.
    """

    seat: int
    observation: ObservationT
    action: ActionT
    legal_actions: tuple[ActionT, ...]


@dataclass(frozen=True, slots=True)
class TDTransition(Generic[ObservationT, ActionT]):
    """A transition between consecutive decisions made by the *same* seat."""

    seat: int
    observation: ObservationT
    action: ActionT
    reward: float
    done: bool
    next_observation: ObservationT | None
    next_action: ActionT | None
    next_legal_actions: tuple[ActionT, ...]


def build_sarsa_transitions(
    turns: Sequence[RecordedTurn[ObservationT, ActionT]],
    terminal_rewards: Sequence[float],
) -> list[TDTransition[ObservationT, ActionT]]:
    """Link chronological turns by seat and attach normalized terminal rewards.

    Parameters
    ----------
    turns:
        Chronological actions from a *completed* round, with each decision's
        own observation and legal actions. No hidden opponent hands needed.
    terminal_rewards:
        Seat-indexed normalized rewards, e.g. LexioEnv.step(...).rewards
        from the terminal step (R/c, c=384 in a three-player round).

    Intermediate same-seat decisions have reward zero. The final decision for
    each seat is terminal even if a different seat finished the game. This
    avoids bootstrapping from a nonexistent next turn.
    """
    if not terminal_rewards:
        raise ValueError("Expected one terminal reward per seat")
    if not turns:
        raise ValueError("Cannot build transitions for an empty round")
    if not all(isfinite(float(reward)) for reward in terminal_rewards):
        raise ValueError("Terminal rewards must be finite")

    next_index: list[int | None] = [None] * len(turns)
    next_by_seat: dict[int, int] = {}
    for index in range(len(turns) - 1, -1, -1):
        turn = turns[index]
        if not isinstance(turn.seat, int) or not 0 <= turn.seat < len(terminal_rewards):
            raise ValueError(f"Invalid seat at turn {index}: {turn.seat!r}")
        if not turn.legal_actions:
            raise ValueError(f"Missing legal actions at turn {index}")
        next_index[index] = next_by_seat.get(turn.seat)
        next_by_seat[turn.seat] = index

    transitions: list[TDTransition[ObservationT, ActionT]] = []
    for index, turn in enumerate(turns):
        successor = next_index[index]
        future = turns[successor] if successor is not None else None
        transitions.append(
            TDTransition(
                seat=turn.seat,
                observation=turn.observation,
                action=turn.action,
                reward=float(terminal_rewards[turn.seat]) if future is None else 0.0,
                done=future is None,
                next_observation=future.observation if future is not None else None,
                next_action=future.action if future is not None else None,
                next_legal_actions=tuple(future.legal_actions) if future is not None else (),
            )
        )
    return transitions


def sarsa_td_target(
    transition: TDTransition[ObservationT, ActionT],
    next_selected_q: float | None = None,
) -> float:
    """Compute r + Q_target(next_own_obs, actually_selected_next_action).

    Gamma is fixed to 1 by D-20. Pass the Q of *the observed next action*,
    never the maximum Q across legal actions. Terminal transitions never
    bootstrap and use the seat's normalized final settlement reward.
    """
    if transition.done:
        return transition.reward
    if transition.next_observation is None or transition.next_action is None:
        raise ValueError("Nonterminal SARSA transition lacks a next same-seat decision")
    if next_selected_q is None or not isfinite(float(next_selected_q)):
        raise ValueError("Nonterminal SARSA target requires a finite next-action Q")
    return transition.reward + float(next_selected_q)
