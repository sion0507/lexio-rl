"""B2 classification belief: per-tile owner probabilities (docs/spec/03-belief.md 4·7절, Spec 5-4 #44).

The classifier g_psi(o, b1) is an MLP (2 hidden layers x 256, D-07) giving 60 x 4 logits.
Tiles outside U and missing seats are masked: owner probabilities are a softmax over the
present seats for u in U and exactly zero elsewhere (D-26). It is trained concurrently
with the policy on the same self-play decisions with its own optimizer, and the policy
receives its output without gradient (D-27). Policy input b2 = [B1 101; owner
probabilities 240 (slot-major 4 x 60, like the Oracle block); expected counts 60
(slot-major 4 x 15)] = 401 (D-102).
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from random import Random
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from lexio_rl.belief import B1_DIM, b1_features, true_owners, unseen_tiles
from lexio_rl.environment import MAX_OPPONENTS, Observation, PublicHistory
from .network import PUBLIC_DIM, TILE_COUNT, encode_observation

NUMBER_COUNT = 15
SUIT_COUNT = 4
CLASSIFIER_INPUT_DIM = TILE_COUNT + PUBLIC_DIM + B1_DIM          # hand 60 + public 381 + B1 101
OWNER_DIM = MAX_OPPONENTS * TILE_COUNT                              # 240
COUNT_DIM = MAX_OPPONENTS * NUMBER_COUNT                            # 60
B2_EXTRA_DIM = OWNER_DIM + COUNT_DIM                                # 300
B2_DIM = B1_DIM + B2_EXTRA_DIM                                      # 401
REQUIRED_OPTIONS = ("belief_learning_rate", "belief_batch_size", "belief_buffer_capacity")
WARMUP_OPTION = "belief_warmup_rounds"


class BeliefClassifier(nn.Module):
    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(CLASSIFIER_INPUT_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, TILE_COUNT * MAX_OPPONENTS),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.net(inputs).view(-1, TILE_COUNT, MAX_OPPONENTS)


def masked_log_probabilities(logits: Tensor, seats: Tensor) -> Tensor:
    """log softmax over present seats; missing seats get -inf (probability 0)."""
    return torch.log_softmax(logits.masked_fill(~seats[:, None, :], float("-inf")), dim=-1)


def owner_probabilities(logits: Tensor, unseen: Tensor, seats: Tensor) -> Tensor:
    """(B, 60, 4): rows of U sum to 1 over present seats; rows outside U and missing seats are 0."""
    probabilities = masked_log_probabilities(logits, seats).exp()
    return probabilities * unseen[:, :, None].to(probabilities.dtype)


def expected_counts(probabilities: Tensor) -> Tensor:
    """(B, 4, 15): c_hat_jk = sum of p(x_u = j) over tiles u of number k."""
    batch = probabilities.shape[0]
    return probabilities.view(batch, NUMBER_COUNT, SUIT_COUNT, MAX_OPPONENTS).sum(dim=2).transpose(1, 2)


def b2_extra_features(probabilities: Tensor) -> Tensor:
    """(B, 300): owner probabilities slot-major (4 x 60) then expected counts (4 x 15)."""
    batch = probabilities.shape[0]
    return torch.cat((
        probabilities.transpose(1, 2).reshape(batch, OWNER_DIM),
        expected_counts(probabilities).reshape(batch, COUNT_DIM),
    ), dim=-1)


def classifier_loss(logits: Tensor, unseen: Tensor, seats: Tensor, owners: Tensor) -> Tensor:
    """Mean cross-entropy of the actual owner over the tiles of U in the batch."""
    log_probabilities = masked_log_probabilities(logits, seats)
    chosen = log_probabilities.gather(-1, owners.clamp(min=0)[..., None]).squeeze(-1)
    return -(chosen[unseen]).mean()


@dataclass(frozen=True)
class ClassifierInput:
    """One decision's classifier input and masks, from my observation and the public history."""

    inputs: Tensor       # (542,) float32
    unseen: Tensor       # (60,) bool
    seats: Tensor        # (4,) bool
    b1: Tensor           # (101,) float32

    @classmethod
    def build(cls, observation: Observation, history: PublicHistory) -> ClassifierInput:
        _, public = encode_observation(observation)
        b1 = torch.from_numpy(b1_features(observation, history))
        hand = torch.from_numpy(observation.hand.astype(np.float32))
        return cls(
            torch.cat((hand, public, b1)),
            torch.from_numpy(unseen_tiles(observation).astype(bool)),
            torch.from_numpy(observation.opponent_mask.astype(bool)),
            b1,
        )


class B2Module:
    """Classifier, its optimizer, FIFO data, sampling RNG and curve accumulators of one run."""

    def __init__(self, options: Mapping[str, Any], device: torch.device, seed: int) -> None:
        missing = [key for key in REQUIRED_OPTIONS if key not in options]
        if missing:
            raise ValueError("B2 requires explicit [trainer_options] values: " + ", ".join(missing))
        self.device = device
        self.learning_rate = float(options["belief_learning_rate"])
        self.batch_size = int(options["belief_batch_size"])
        self.capacity = int(options["belief_buffer_capacity"])
        self.warmup_rounds = int(options.get(WARMUP_OPTION, 0))
        if self.learning_rate <= 0 or min(self.batch_size, self.capacity) <= 0 or self.warmup_rounds < 0:
            raise ValueError("Invalid B2 classifier options")
        self.classifier = BeliefClassifier().to(device)
        self.optimizer = torch.optim.Adam(self.classifier.parameters(), lr=self.learning_rate)
        # (inputs, unseen, seats, owners) per self-play decision of every seat.
        self.buffer: deque[tuple[Tensor, Tensor, Tensor, Tensor]] = deque(maxlen=self.capacity)
        # Separate stream: classifier batches never shift the policy's exploration RNG.
        self.rng = Random(f"lexio-rl/b2-classifier/{seed}")
        self.updates = 0

    @torch.no_grad()
    def log_probabilities(self, sample: ClassifierInput) -> Tensor:
        """(60, 4) float64 masked log-probabilities of one decision (for metrics)."""
        self.classifier.eval()
        logits = self.classifier(sample.inputs[None].to(self.device)).double()
        return masked_log_probabilities(logits, sample.seats[None].to(self.device))[0].cpu()

    @torch.no_grad()
    def probabilities(self, sample: ClassifierInput) -> Tensor:
        """(1, 60, 4) owner probabilities on CPU (float32), stop-gradient by construction."""
        self.classifier.eval()
        logits = self.classifier(sample.inputs[None].to(self.device))
        return owner_probabilities(logits, sample.unseen[None].to(self.device),
                                   sample.seats[None].to(self.device)).cpu()

    def numpy_probabilities(self, observation: Observation, history: PublicHistory) -> np.ndarray:
        """Belief source for belief.csv: (60, 4) tile-major float64."""
        sample = ClassifierInput.build(observation, history)
        probabilities = self.log_probabilities(sample).exp()
        return (probabilities * sample.unseen[:, None]).numpy()

    def collect(self, sample: ClassifierInput, observation: Observation,
                true_hands: Sequence[Sequence[int]]) -> None:
        owners = torch.from_numpy(true_owners(observation, true_hands))
        self.buffer.append((sample.inputs, sample.unseen, sample.seats, owners))

    def update(self) -> float:
        batch = self.rng.sample(list(self.buffer), min(self.batch_size, len(self.buffer)))
        inputs, unseen, seats, owners = (torch.stack(column).to(self.device) for column in zip(*batch))
        self.classifier.train()
        loss = classifier_loss(self.classifier(inputs), unseen, seats, owners)
        if not torch.isfinite(loss):
            raise FloatingPointError("B2 classifier loss is not finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        return float(loss.detach().item())

    def state(self) -> dict[str, Any]:
        return {
            "classifier": self.classifier.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "buffer": list(self.buffer),
            "rng": self.rng.getstate(),
            "updates": self.updates,
        }

    def restore(self, state: Mapping[str, Any]) -> None:
        self.classifier.load_state_dict(state["classifier"])
        self.optimizer.load_state_dict(state["optimizer"])
        for slot in self.optimizer.state.values():
            for key, value in slot.items():
                if isinstance(value, Tensor):
                    slot[key] = value.to(self.device)
        self.buffer = deque((tuple(item) for item in state["buffer"]), maxlen=self.capacity)
        self.rng.setstate(state["rng"])
        self.updates = int(state["updates"])
