"""Shared same-seat replay/target-network flow for Spec 4 TD methods.

MC Q owns the common scorer, epsilon schedule, FIFO sampling convention and
round/update loop. TD methods specialize collection, targets and persistence.
Issue #30 can override only ``_targets`` to maximize next legal target scores.
"""
from collections import deque
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch import Tensor

from lexio_rl import LexioEnv
from lexio_rl.experiments.interfaces import TrainingContext
from lexio_rl.td_transitions import RecordedTurn, TDTransition, build_sarsa_transitions
from .mc_q import MonteCarloQTrainer
from .network import encode_action, encode_observation

EncodedState = tuple[Tensor, Tensor]
EncodedTransition = TDTransition[EncodedState, Tensor]


class TDTrainer(MonteCarloQTrainer):
    checkpoint_file = "td.pt"

    def __init__(self, context: TrainingContext) -> None:
        if "target_update_interval" not in context.options:
            raise ValueError("TD requires explicit target_update_interval")
        super().__init__(context)
        self.target_update_interval = int(context.options["target_update_interval"])
        if self.target_update_interval <= 0:
            raise ValueError("target_update_interval must be positive")
        self.target_model = deepcopy(self.model).eval().requires_grad_(False)
        self.target_syncs = 0
        self.buffer = deque(maxlen=self.capacity)

    def _play_round(self) -> int:
        env = LexioEnv()
        observation = env.reset(self.context.num_players, seed=self.rng.getrandbits(64))
        turns = []
        while True:
            actions = env.legal_actions()
            action = self._training_action(observation, actions)
            # Retain the actual behavior action, including exploratory choices.
            turns.append(RecordedTurn(observation.seat, observation, action, tuple(actions)))
            outcome = env.step(action)
            if outcome.done:
                transitions = build_sarsa_transitions(turns, outcome.rewards)
                for item in transitions:
                    self.buffer.append(TDTransition(
                        item.seat, encode_observation(item.observation),
                        encode_action(item.action), item.reward, item.done,
                        encode_observation(item.next_observation) if not item.done else None,
                        encode_action(item.next_action) if not item.done else None,
                        tuple(encode_action(a) for a in item.next_legal_actions),
                    ))
                return len(turns)
            observation = outcome.observation

    def _targets(self, batch: Sequence[EncodedTransition]) -> Tensor:
        """Return detached TD targets; each method supplies its bootstrap rule."""
        raise NotImplementedError

    def _update(self) -> float:
        batch = self.rng.sample(list(self.buffer), min(self.batch_size, len(self.buffer)))
        self.model.train()
        predictions = self.model([x.observation for x in batch], [x.action for x in batch])
        # Also enforce no-gradient targets for future TD subclasses.
        with torch.no_grad():
            targets = self._targets(batch)
        if not torch.isfinite(predictions).all() or not torch.isfinite(targets).all():
            raise FloatingPointError("TD Q values or targets are not finite")
        loss = nn.functional.mse_loss(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("TD loss is not finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates_done += 1
        if self.updates_done % self.target_update_interval == 0:
            self.target_model.load_state_dict(self.model.state_dict())
            self.target_syncs += 1
        return float(loss.detach().item())

    def train(self, num_rounds: int) -> Mapping[str, float]:
        common = super().train(num_rounds)
        stats = {key.replace("mc_q_", "td_"): value for key, value in common.items()}
        stats.update(td_rounds=float(self.rounds_trained),
                     td_optimizer_steps=float(self.updates_done),
                     td_target_syncs=float(self.target_syncs))
        return stats

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        snapshot = {
            "version": 2, "algorithm": self.checkpoint_file,
            "options": dict(self.context.options), "num_players": self.context.num_players,
            "total_rounds": self.total_rounds,
            "model": self.model.state_dict(), "target_model": self.target_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            # Only tensors and builtin containers: weights_only=True is sufficient.
            "buffer": [(x.seat, x.observation, x.action, x.reward, x.done,
                        x.next_observation, x.next_action, x.next_legal_actions)
                       for x in self.buffer],
            "rng": self.rng.getstate(), "torch_rng": torch.get_rng_state(),
            "rounds_trained": self.rounds_trained, "updates_done": self.updates_done,
            "target_syncs": self.target_syncs,
        }
        if self.device.type == "cuda":
            snapshot["cuda_rng"] = torch.cuda.get_rng_state_all()
        if self.device.type == "mps":
            snapshot["mps_rng"] = torch.mps.get_rng_state()
        temporary = directory / (self.checkpoint_file + ".tmp")
        torch.save(snapshot, temporary)
        temporary.replace(directory / self.checkpoint_file)

    def load(self, directory: Path) -> None:
        snapshot = torch.load(directory / self.checkpoint_file, map_location="cpu", weights_only=True)
        if snapshot.get("version") != 2 or snapshot.get("algorithm") != self.checkpoint_file:
            raise ValueError("Unsupported TD checkpoint schema or algorithm")
        if (snapshot["options"] != dict(self.context.options)
                or snapshot["num_players"] != self.context.num_players):
            raise ValueError("Checkpoint configuration differs from this run")
        if snapshot.get("total_rounds") != self.total_rounds:
            raise ValueError(
                "Checkpoint total_rounds differs from this run; the epsilon schedule would change"
            )
        self.model.load_state_dict(snapshot["model"])
        self.target_model.load_state_dict(snapshot["target_model"])
        self.optimizer.load_state_dict(snapshot["optimizer"])
        self.buffer = deque((TDTransition(*x) for x in snapshot["buffer"]), maxlen=self.capacity)
        self.rng.setstate(snapshot["rng"])
        torch.set_rng_state(snapshot["torch_rng"])
        if self.device.type == "cuda" and "cuda_rng" in snapshot:
            torch.cuda.set_rng_state_all(snapshot["cuda_rng"])
        if self.device.type == "mps" and "mps_rng" in snapshot:
            torch.mps.set_rng_state(snapshot["mps_rng"])
        self.rounds_trained = int(snapshot["rounds_trained"])
        self.updates_done = int(snapshot["updates_done"])
        self.target_syncs = int(snapshot["target_syncs"])
