"""Same-seat SARSA with the shared MC Q scorer (gamma=1, D-20)."""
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


class SarsaAgent(MonteCarloQAgent):
    name = "SARSA"

    def select_action(self, observation: Observation, legal_actions: Sequence[Action],
                      rng: Random, *, public_history: PublicHistory | None = None,
                      true_hands: Sequence[Sequence[int]] | None = None) -> Action:
        if not legal_actions:
            raise ValueError("No legal actions")
        scores = self._scores(observation, legal_actions, public_history, true_hands)
        return legal_actions[_finite_argmax(scores)]


def _finite_argmax(scores: Tensor) -> int:
    if not torch.isfinite(scores).all():
        raise FloatingPointError("SARSA action scores are not finite")
    return int(scores.argmax().item())


class SarsaTrainer(TDTrainer):
    checkpoint_file = "sarsa.pt"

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
        if indices:
            future = [batch[i] for i in indices]
            if any(x.next_observation is None or x.next_action is None for x in future):
                raise ValueError("Nonterminal transition lacks next same-seat decision")
            self.target_model.eval()
            targets[indices] += self.target_model(
                [x.next_observation for x in future], [x.next_action for x in future])
        return targets

    def agent_factory(self) -> AgentFactory:
        return lambda: SarsaAgent(self.model, self.belief)
