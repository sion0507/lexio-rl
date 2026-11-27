"""Same-seat Q-learning with the shared scorer (gamma=1, D-20, Spec 4-4).

Reuses the TD collection, FIFO replay, MSE update, target synchronization and
checkpointing of ``TDTrainer``. Only the bootstrap differs from SARSA: the
target is the frozen target network's maximum over the *next same-seat legal
actions* recorded during collection, not the action that was actually chosen.
Terminal transitions use the normalized final reward and never bootstrap.
"""
from collections.abc import Sequence
from random import Random

import torch
from torch import Tensor

from lexio_rl.environment import Action, Observation, PublicHistory
from lexio_rl.experiments.interfaces import AgentFactory
from .belief_input import EncodedState
from .mc_q import MonteCarloQAgent
from .network import encode_action
from .td import EncodedTransition, TDTrainer


class QLearningAgent(MonteCarloQAgent):
    """Greedy legal-only evaluation agent (no exploration, rng unused)."""

    name = "Q-learning"

    def select_action(self, observation: Observation, legal_actions: Sequence[Action],
                      rng: Random, *, public_history: PublicHistory | None = None,
                      true_hands: Sequence[Sequence[int]] | None = None) -> Action:
        if not legal_actions:
            raise ValueError("No legal actions")
        scores = self._scores(observation, legal_actions, public_history, true_hands)
        return legal_actions[_finite_argmax(scores)]


def _finite_argmax(scores: Tensor) -> int:
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Q-learning action scores are not finite")
    return int(scores.argmax().item())


class QLearningTrainer(TDTrainer):
    checkpoint_file = "q_learning.pt"

    def _training_action(self, state: EncodedState, actions: Sequence[Action]) -> Action:
        if not actions:
            raise ValueError("No legal actions")
        if self.rng.random() < self.epsilon:
            return self.rng.choice(actions)
        self.model.eval()
        with torch.inference_mode():
            scores = self.model.score_actions(state, [encode_action(a) for a in actions])
        return actions[_finite_argmax(scores)]

    @torch.no_grad()
    def _targets(self, batch: Sequence[EncodedTransition]) -> Tensor:
        targets = torch.tensor([x.reward for x in batch], dtype=torch.float32, device=self.device)
        indices = [i for i, x in enumerate(batch) if not x.done]
        if not indices:
            return targets
        future = [batch[i] for i in indices]
        if any(x.next_observation is None or not x.next_legal_actions for x in future):
            raise ValueError("Nonterminal transition lacks next same-seat legal actions")
        self.target_model.eval()
        # Embed each next state once, then score only its own legal candidates.
        states = self.target_model.state_embedding([x.next_observation for x in future])
        actions = self.target_model.action_mlp(torch.stack(
            [a for x in future for a in x.next_legal_actions]
        ).to(device=states.device, dtype=torch.float32))
        row_of_action = torch.repeat_interleave(
            torch.arange(len(future), device=states.device),
            torch.tensor([len(x.next_legal_actions) for x in future], device=states.device),
        )
        scores = (actions * states[row_of_action]).sum(dim=-1)
        maxima = torch.full((len(future),), float("-inf"), device=states.device)
        maxima = maxima.scatter_reduce(0, row_of_action, scores, reduce="amax")
        targets[indices] += maxima.to(targets.device)
        return targets

    def agent_factory(self) -> AgentFactory:
        return lambda: QLearningAgent(self.model, self.belief)
