"""B3 generative belief: conditional VAE over whole owner assignments (docs/spec/03-belief.md 5절, Spec 6 #61).

- Condition y = MLP(classifier input: hand, public, B1), the same 542 inputs as the B2 classifier.
- Encoder q(z | x, y) (training only), conditional prior p(z | y), decoder p(x | z, y) = prod over u in U of a
  categorical over the present opponent slots (masked like B2, D-26). z has 32 dimensions.
- Loss: negative ELBO = sum over U of -log p(x*_u | z, y) + kl_weight * KL(q || p), batch mean.
- Sampling (D-26): z ~ p(z | y), then Gumbel top-k on the decoder log-probabilities: slot 0 takes the
  n_0 unassigned tiles with the largest log p + Gumbel, then slot 1, ...; the last slot takes the rest.
  Counts match exactly, my hand and played tiles are never assigned, and an unplayed cloud 3 stays
  with the starting seat (public). The same sampler takes B2 log-probabilities (D-25, D-49 B4-B2).
- Policy input b3 (D-22): 148 combination-level features from K = 32 samples (see ``b3_features``).
The VAE trains with its own optimizer on the B2 classifier's (input, actual owners) buffer, one step
per policy step, and the policy gets its features without gradient (D-27).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from random import Random
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from lexio_rl._combinations import combinations_for_hand
from lexio_rl._tiles import CLOUD_THREE, MAX_NUMBERS, NUMBER_COUNT, SUIT_COUNT, TILE_COUNT
from lexio_rl.belief import COMBINATION_SIZES, ONE_TILES, TWO_TILES, floor_combination, num_players, opponent_count
from lexio_rl.environment import MAX_OPPONENTS, Observation, PublicHistory
from .b2 import CLASSIFIER_INPUT_DIM, B2Module, ClassifierInput, masked_log_probabilities

LATENT_DIM = 32
HIDDEN = 256
SAMPLES = 32                                                       # K (D-22)
B3_SECTIONS = (
    ("beats_floor", MAX_OPPONENTS),
    ("beats_my_best", MAX_OPPONENTS * len(COMBINATION_SIZES)),
    ("holds_two_one", MAX_OPPONENTS * 2),
    ("count_mean", MAX_OPPONENTS * NUMBER_COUNT),
    ("count_variance", MAX_OPPONENTS * NUMBER_COUNT),
)
B3_FEATURE_DIM = sum(size for _, size in B3_SECTIONS)             # 148
REQUIRED_OPTIONS = ("vae_learning_rate", "vae_kl_weight")
ANNEAL_OPTION = "vae_kl_anneal_fraction"   # optional: beta ramps 0 -> vae_kl_weight over this share of the run (03 5절, D-129)
FREQUENCY_SMOOTHING = 0.5    # belief.csv: owner probability = (count + 0.5) / (K + 0.5 * opponents) (03 8절)


def _mlp(inputs: int, outputs: int, layers: int = 2) -> nn.Sequential:
    modules: list[nn.Module] = []
    width = inputs
    for _ in range(layers):
        modules += [nn.Linear(width, HIDDEN), nn.ReLU()]
        width = HIDDEN
    return nn.Sequential(*modules, nn.Linear(width, outputs))


class ConditionalVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.condition = nn.Sequential(_mlp(CLASSIFIER_INPUT_DIM, HIDDEN, 1), nn.ReLU())
        self.encoder = _mlp(MAX_OPPONENTS * TILE_COUNT + HIDDEN, 2 * LATENT_DIM, 1)
        self.prior = _mlp(HIDDEN, 2 * LATENT_DIM, 1)
        self.decoder = _mlp(LATENT_DIM + HIDDEN, TILE_COUNT * MAX_OPPONENTS)

    def decode(self, z: Tensor, y: Tensor) -> Tensor:
        return self.decoder(torch.cat((z, y), dim=-1)).view(-1, TILE_COUNT, MAX_OPPONENTS)

    def loss(self, inputs: Tensor, unseen: Tensor, seats: Tensor, owners: Tensor,
             kl_weight: float, noise: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(negative ELBO, reconstruction, KL), batch means; ``noise`` is the reparameterization N(0, 1)."""
        y = self.condition(inputs)
        x = torch.zeros(len(owners), TILE_COUNT, MAX_OPPONENTS, device=inputs.device)
        x.scatter_(2, owners.clamp(min=0)[:, :, None], 1.0)
        x = (x * unseen[:, :, None]).flatten(1)
        mu_q, log_var_q = self.encoder(torch.cat((x, y), dim=1)).chunk(2, dim=1)
        mu_p, log_var_p = self.prior(y).chunk(2, dim=1)
        z = mu_q + (0.5 * log_var_q).exp() * noise
        log_probs = masked_log_probabilities(self.decode(z, y), seats)
        picked = log_probs.gather(2, owners.clamp(min=0)[:, :, None])[:, :, 0]
        reconstruction = -(picked * unseen).sum(dim=1).mean()
        kl = 0.5 * (log_var_p - log_var_q + (log_var_q.exp() + (mu_q - mu_p) ** 2) / log_var_p.exp() - 1)
        kl = kl.sum(dim=1).mean()
        return reconstruction + kl_weight * kl, reconstruction, kl

    def sample_log_probabilities(self, inputs: Tensor, seats: Tensor, noise: Tensor) -> Tensor:
        """(K, 60, 4) masked decoder log-probabilities for K prior draws of one decision."""
        y = self.condition(inputs[None])
        mu_p, log_var_p = self.prior(y).chunk(2, dim=1)
        z = mu_p + (0.5 * log_var_p).exp() * noise
        return masked_log_probabilities(self.decode(z, y.expand(len(noise), -1)), seats[None].expand(len(noise), -1))


def gumbel_top_k_owners(log_probabilities: Tensor, unseen: np.ndarray, counts: Sequence[int],
                        fixed: Mapping[int, int], generator: torch.Generator) -> np.ndarray:
    """(K, 60) opponent slot per tile (-1 outside U) with exactly ``counts[j]`` tiles per slot (D-26).

    ``log_probabilities`` is (K, 60, 4) or (60, 4) on any device; ``fixed`` pins tiles to slots.
    """
    log_p = log_probabilities.detach().to("cpu", torch.float64)
    if log_p.dim() == 2:
        log_p = log_p[None]
    samples = len(log_p)
    need = list(counts)
    free = torch.from_numpy(np.asarray(unseen, dtype=bool)).repeat(samples, 1)
    owners = torch.full((samples, TILE_COUNT), -1, dtype=torch.int64)
    for tile, slot in fixed.items():
        if not free[0, tile]:
            raise ValueError("A fixed tile must be unseen")
        owners[:, tile] = slot
        free[:, tile] = False
        need[slot] -= 1
    if min(need) < 0 or sum(need) != int(free[0].sum()):
        raise ValueError("Slot counts must add up to the unassigned unseen tiles")
    for slot in range(len(need) - 1):
        if need[slot] == 0:
            continue
        uniform = torch.rand((samples, TILE_COUNT), generator=generator, dtype=torch.float64).clamp(1e-12, 1 - 1e-12)
        keys = log_p[:, :, slot] - torch.log(-torch.log(uniform))
        keys = keys.masked_fill(~free, float("-inf"))
        chosen = keys.topk(need[slot], dim=1).indices
        owners.scatter_(1, chosen, slot)
        free.scatter_(1, chosen, False)
    owners[free] = len(need) - 1
    return owners.numpy()


def sampler_constraints(observation: Observation, history: PublicHistory) -> tuple[list[int], dict[int, int]]:
    """Opponent slot counts and pinned tiles (an unplayed cloud 3 stays with the starting seat)."""
    players = num_players(observation)
    counts = [int(c) for c in observation.opponent_remaining_counts[: players - 1]]
    fixed: dict[int, int] = {}
    played = observation.played_tiles.astype(bool)
    if not observation.hand[CLOUD_THREE] and not played[CLOUD_THREE]:
        fixed[CLOUD_THREE] = (history.starting_player - observation.seat - 1) % players
    return counts, fixed


@lru_cache(maxsize=200_000)
def best_rank_keys(hand: tuple[int, ...], max_number: int) -> dict[int, tuple[int, ...]]:
    """Highest rank key of each combination size the hand can play."""
    best: dict[int, tuple[int, ...]] = {}
    for combination in combinations_for_hand(hand, COMBINATION_SIZES, max_number):
        size = len(combination.tiles)
        key = combination.rank_key
        if size not in best or key > best[size]:
            best[size] = key
    return best


def b3_features(observation: Observation, owners: np.ndarray) -> np.ndarray:
    """148 features from K sampled assignments (D-22, 03 5절 table), slot-major, missing slots zero.

    beats_floor[j]: share of samples where slot j holds a combination beating the current floor (0 when leading).
    beats_my_best[j, s]: share where slot j beats my highest size-s combination (0 if I have none), s in 1, 2, 3, 5.
    holds_two_one[j]: share where slot j holds a 2, and a 1. count_mean/variance[j, k]: tiles of number k.
    """
    max_number = MAX_NUMBERS[num_players(observation)]
    opponents = opponent_count(observation)
    floor = floor_combination(observation)
    mine = best_rank_keys(tuple(int(t) for t in np.flatnonzero(observation.hand)), max_number)
    samples = len(owners)
    beats_floor = np.zeros(MAX_OPPONENTS)
    beats_mine = np.zeros((MAX_OPPONENTS, len(COMBINATION_SIZES)))
    two_one = np.zeros((MAX_OPPONENTS, 2))
    counts = np.zeros((samples, MAX_OPPONENTS, NUMBER_COUNT))
    for k in range(samples):
        for slot in range(opponents):
            tiles = np.flatnonzero(owners[k] == slot)
            counts[k, slot] = np.bincount(tiles // SUIT_COUNT, minlength=NUMBER_COUNT)
            best = best_rank_keys(tuple(int(t) for t in tiles), max_number)
            if floor is not None:
                size = len(floor.tiles)
                beats_floor[slot] += size in best and best[size] > floor.rank_key
            for index, size in enumerate(COMBINATION_SIZES):
                beats_mine[slot, index] += size in mine and size in best and best[size] > mine[size]
            two_one[slot] += (np.isin(tiles, TWO_TILES).any(), np.isin(tiles, ONE_TILES).any())
    features = np.concatenate((
        beats_floor / samples, (beats_mine / samples).reshape(-1), (two_one / samples).reshape(-1),
        counts.mean(axis=0).reshape(-1), counts.var(axis=0).reshape(-1),
    )).astype(np.float32)
    assert features.size == B3_FEATURE_DIM
    return features


def frequency_probabilities(observation: Observation, owners: np.ndarray) -> np.ndarray:
    """(60, 4) owner probabilities from sample frequencies with additive smoothing (belief.csv, 03 8절)."""
    opponents = opponent_count(observation)
    unseen = owners[0] >= 0
    probabilities = np.zeros((TILE_COUNT, MAX_OPPONENTS))
    for slot in range(opponents):
        probabilities[:, slot] = (owners == slot).sum(axis=0)
    probabilities[:, :opponents] += FREQUENCY_SMOOTHING
    probabilities[:, :opponents] /= len(owners) + FREQUENCY_SMOOTHING * opponents
    probabilities[~unseen] = 0.0
    return probabilities


class B3Module:
    """VAE, its optimizer, batch RNG and sampling noise of one run; data comes from the B2 buffer."""

    def __init__(self, options: Mapping[str, Any], device: torch.device, seed: int, b2: B2Module) -> None:
        missing = [key for key in REQUIRED_OPTIONS if key not in options]
        if missing:
            raise ValueError("B3 requires explicit [trainer_options] values: " + ", ".join(missing))
        self.learning_rate = float(options["vae_learning_rate"])
        self.kl_weight = float(options["vae_kl_weight"])
        self.anneal_fraction = float(options.get(ANNEAL_OPTION, 0.0))
        if self.learning_rate <= 0 or self.kl_weight < 0 or not 0 <= self.anneal_fraction <= 1:
            raise ValueError("Invalid B3 VAE options")
        self.device = device
        self.b2 = b2
        self.vae = ConditionalVAE().to(device)
        self.optimizer = torch.optim.Adam(self.vae.parameters(), lr=self.learning_rate)
        self.rng = Random(f"lexio-rl/b3-vae/{seed}")                      # batches
        self.noise = torch.Generator().manual_seed(Random(f"lexio-rl/b3-noise/{seed}").getrandbits(63))
        self.updates = 0
        self.last_reconstruction = 0.0
        self.last_kl = 0.0

    def kl_scale(self, rounds_trained: int, total_rounds: int | None) -> float:
        """Linear KL warm-up: 0 at the start, 1 after ``anneal_fraction`` of the run's rounds."""
        if not self.anneal_fraction or not total_rounds:
            return 1.0
        return min(1.0, rounds_trained / (self.anneal_fraction * total_rounds))

    def update(self, kl_scale: float = 1.0) -> float:
        batch = self.rng.sample(list(self.b2.buffer), min(self.b2.batch_size, len(self.b2.buffer)))
        inputs, unseen, seats, owners = (torch.stack(column).to(self.device) for column in zip(*batch))
        noise = torch.randn((len(batch), LATENT_DIM), generator=self.noise).to(self.device)
        self.vae.train()
        loss, reconstruction, kl = self.vae.loss(inputs, unseen, seats, owners, self.kl_weight * kl_scale, noise)
        if not torch.isfinite(loss):
            raise FloatingPointError("B3 VAE loss is not finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        self.last_reconstruction, self.last_kl = float(reconstruction.detach()), float(kl.detach())
        return float(loss.detach().item())

    @torch.no_grad()
    def sample_owners(self, sample: ClassifierInput, observation: Observation, history: PublicHistory,
                      generator: torch.Generator | None = None, samples: int = SAMPLES) -> np.ndarray:
        """(K, 60) sampled owner slots for one decision; ``generator`` defaults to the run's own noise."""
        generator = self.noise if generator is None else generator
        self.vae.eval()
        noise = torch.randn((samples, LATENT_DIM), generator=generator).to(self.device)
        log_p = self.vae.sample_log_probabilities(sample.inputs.to(self.device), sample.seats.to(self.device), noise)
        counts, fixed = sampler_constraints(observation, history)
        return gumbel_top_k_owners(log_p, sample.unseen.numpy(), counts, fixed, generator)

    def state(self) -> dict[str, Any]:
        return {"vae": self.vae.state_dict(), "optimizer": self.optimizer.state_dict(), "rng": self.rng.getstate(),
                "noise": self.noise.get_state(), "updates": self.updates}

    def restore(self, state: Mapping[str, Any]) -> None:
        self.vae.load_state_dict(state["vae"])
        self.optimizer.load_state_dict(state["optimizer"])
        for slot in self.optimizer.state.values():
            for key, value in slot.items():
                if isinstance(value, Tensor):
                    slot[key] = value.to(self.device)
        self.rng.setstate(state["rng"])
        self.noise.set_state(state["noise"])
        self.updates = int(state["updates"])
