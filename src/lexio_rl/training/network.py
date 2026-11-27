"""Shared action-conditioned neural network for all Spec 4 algorithms."""
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from lexio_rl.environment import Action, Observation

TILE_COUNT = 60
PAD_TILE = TILE_COUNT
PUBLIC_DIM = 60 + 8 + 1 + 60 + 4 * 60 + 4 + 1 + 3 + 4
ACTION_DIM = 60 + 9 + 15 + 1


def encode_observation(obs: Observation) -> tuple[Tensor, Tensor]:
    """Encode own hand and public observations only (never actual opponent hands)."""
    ids = torch.from_numpy(np.flatnonzero(obs.hand).astype(np.int64))
    if ids.numel() == 0:
        raise ValueError("The acting player has no tiles")
    public = np.concatenate((
        obs.floor_tiles.reshape(-1),
        obs.floor_kind.reshape(-1),
        np.asarray([int(obs.is_leading)], dtype=np.int8),
        obs.played_tiles.reshape(-1),
        obs.opponent_played_tiles.reshape(-1),
        obs.opponent_remaining_counts.reshape(-1),
        np.asarray([obs.consecutive_passes], dtype=np.int8),
        obs.num_players_one_hot.reshape(-1),
        obs.opponent_mask.reshape(-1),
    )).astype(np.float32)
    if public.size != PUBLIC_DIM:
        raise ValueError(f"Expected {PUBLIC_DIM} public features, got {public.size}")
    return ids, torch.from_numpy(public)


def encode_action(action: Action) -> Tensor:
    """Each legal action has 60 tiles + 9 kinds + 15 ranks + remaining count."""
    f = action.features
    vector = np.concatenate((
        f.tiles.reshape(-1), f.kind.reshape(-1),
        f.representative_number.reshape(-1),
        np.asarray([f.remaining_count], dtype=np.float32),
    )).astype(np.float32)
    if vector.size != ACTION_DIM:
        raise ValueError(f"Expected {ACTION_DIM} action features, got {vector.size}")
    return torch.from_numpy(vector)


class LexioActionScorer(nn.Module):
    """State/legality-conditioned scorer reused by PPO, MC Q, SARSA and Q-learning."""

    def __init__(self, dim: int = 256, heads: int = 4, belief_dim: int = 0) -> None:
        """``belief_dim`` features follow the public vector into the same public MLP (Spec 5).
        With 0 the module, its parameters and its initialization are exactly stage 1 (D-80)."""
        super().__init__()
        if dim <= 0 or dim % heads != 0:
            raise ValueError("dim must be positive and divisible by heads")
        if belief_dim < 0:
            raise ValueError("belief_dim must be nonnegative")
        self.dim = dim
        self.belief_dim = belief_dim
        self.tile_embedding = nn.Embedding(TILE_COUNT + 1, dim, padding_idx=PAD_TILE)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 2,
            dropout=0.0, batch_first=True, activation="gelu",
        )
        self.hand_attention = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.public_mlp = self._mlp(PUBLIC_DIM + belief_dim, dim)
        self.state_mlp = self._mlp(2 * dim, dim)
        self.action_mlp = self._mlp(ACTION_DIM, dim)
        self.value_head = nn.Linear(dim, 1)  # PPO only; shared state encoder.

    @staticmethod
    def _mlp(input_dim: int, dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def state_embedding(self, states: Sequence[tuple[Tensor, Tensor]]) -> Tensor:
        if not states:
            raise ValueError("Empty state batch")
        device = self.tile_embedding.weight.device
        lengths = [int(hand.numel()) for hand, _ in states]
        ids = torch.full((len(states), max(lengths)), PAD_TILE, dtype=torch.long, device=device)
        mask = torch.ones_like(ids, dtype=torch.bool)
        for i, (hand, _) in enumerate(states):
            ids[i, :lengths[i]] = hand.to(device=device, dtype=torch.long)
            mask[i, :lengths[i]] = False
        values = self.hand_attention(self.tile_embedding(ids), src_key_padding_mask=mask)
        values = values.masked_fill(mask.unsqueeze(-1), 0)
        pooled = values.sum(dim=1) / torch.tensor(lengths, device=device).unsqueeze(-1)
        public = torch.stack([x for _, x in states]).to(device=device, dtype=torch.float32)
        return self.state_mlp(torch.cat((pooled, self.public_mlp(public)), dim=-1))

    def forward(self, states: Sequence[tuple[Tensor, Tensor]], actions: Sequence[Tensor]) -> Tensor:
        if len(states) != len(actions):
            raise ValueError("State and action counts must match")
        state_vectors = self.state_embedding(states)
        action_vectors = self.action_mlp(
            torch.stack(tuple(actions)).to(device=state_vectors.device, dtype=torch.float32)
        )
        return (state_vectors * action_vectors).sum(dim=-1)

    def score_actions(self, state: tuple[Tensor, Tensor], actions: Sequence[Tensor]) -> Tensor:
        if not actions:
            raise ValueError("No legal action candidates")
        state_vector = self.state_embedding([state])[0]
        action_vectors = self.action_mlp(
            torch.stack(tuple(actions)).to(device=state_vector.device, dtype=torch.float32)
        )
        return action_vectors @ state_vector

    def state_value(self, states: Sequence[tuple[Tensor, Tensor]]) -> Tensor:
        return self.value_head(self.state_embedding(states)).squeeze(-1)
