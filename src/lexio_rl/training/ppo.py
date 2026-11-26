"""PPO for Spec 4-2 (#28, docs/spec/04-training.md section 3, D-82~D-85).

The policy is a softmax over the shared scorer's legal-action scores and the value
is the scorer's linear head on the same state embedding (D-80, network.py). One
network plays every seat. GAE links each seat's own consecutive decisions only
(gamma = 1, V = 0 after the seat's last decision, reward R/c on that decision).

Pure helpers (``legal_logits_and_values``, ``gae_by_seat``, ``ppo_loss``,
``sample_index``) are kept separate from the trainer so that the formulas can be
checked on short hand-made trajectories.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from random import Random

import torch
from torch import Tensor

from .network import LexioActionScorer

ADVANTAGE_EPS = 1e-8

EncodedState = tuple[Tensor, Tensor]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def legal_logits_and_values(
    model: LexioActionScorer,
    states: Sequence[EncodedState],
    legal_sets: Sequence[Sequence[Tensor]],
) -> tuple[Tensor, Tensor, Tensor]:
    """Score every legal action of every state, embedding each state once.

    Returns ``(logits [B, K], mask [B, K], values [B])`` where ``K`` is the
    largest number of legal actions in the batch. Padding positions hold
    ``-inf`` so they receive zero probability; ``mask`` is True for real
    candidates. The score is the same state-action dot product as
    ``LexioActionScorer.score_actions`` and the value is its PPO head.
    """
    if len(states) != len(legal_sets):
        raise ValueError("Expected one legal action list per state")
    if not states:
        raise ValueError("Empty state batch")
    counts = [len(actions) for actions in legal_sets]
    if min(counts) == 0:
        raise ValueError("Every state needs at least one legal action")
    embeddings = model.state_embedding(states)
    device = embeddings.device
    actions = model.action_mlp(torch.stack(
        [action for legal in legal_sets for action in legal]
    ).to(device=device, dtype=torch.float32))
    rows = torch.repeat_interleave(
        torch.arange(len(states), device=device), torch.tensor(counts, device=device)
    )
    columns = torch.cat([torch.arange(count, device=device) for count in counts])
    scores = (actions * embeddings[rows]).sum(dim=-1)
    width = max(counts)
    logits = torch.full((len(states), width), float("-inf"), device=device, dtype=scores.dtype)
    logits = logits.index_put((rows, columns), scores)
    mask = torch.zeros((len(states), width), dtype=torch.bool, device=device)
    mask[rows, columns] = True
    values = model.value_head(embeddings).squeeze(-1)
    return logits, mask, values


def gae_by_seat(
    seats: Sequence[int],
    last: Sequence[bool],
    rewards: Sequence[float],
    values: Sequence[float] | Tensor,
    lam: float,
) -> tuple[Tensor, Tensor]:
    """GAE over each seat's own decisions in chronological order (gamma = 1).

    ``last[i]`` marks a seat's final decision of its round; the value after it
    is 0 and nothing is bootstrapped across rounds. Other seats' decisions in
    between are skipped, so the "next state" of a decision is the same seat's
    next decision (D-20). Returns ``(advantages, returns)`` with
    ``returns = advantages + values`` (docs/spec/04-training.md section 3).
    """
    if not 0 <= lam <= 1:
        raise ValueError("gae_lambda must be in [0, 1]")
    values = [float(v) for v in (values.tolist() if isinstance(values, Tensor) else values)]
    size = len(seats)
    if not (len(last) == len(rewards) == len(values) == size):
        raise ValueError("seats, last, rewards and values must have the same length")
    advantages = [0.0] * size
    following: dict[int, tuple[float, float]] = {}   # seat -> (value, advantage) of its next decision
    for index in range(size - 1, -1, -1):
        seat = seats[index]
        if last[index]:
            next_value, next_advantage = 0.0, 0.0
        elif seat in following:
            next_value, next_advantage = following[seat]
        else:
            raise ValueError(
                f"Decision {index} of seat {seat} is not marked last but has no later decision"
            )
        delta = float(rewards[index]) + next_value - values[index]
        advantages[index] = delta + lam * next_advantage
        following[seat] = (values[index], advantages[index])
    adv = torch.tensor(advantages, dtype=torch.float32)
    return adv, adv + torch.tensor(values, dtype=torch.float32)


def ppo_loss(
    logits: Tensor,
    mask: Tensor,
    chosen: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    returns: Tensor,
    values: Tensor,
    *,
    clip_epsilon: float,
    value_coef: float,
    entropy_coef: float,
) -> tuple[Tensor, dict[str, float]]:
    """Clipped PPO objective + value MSE - entropy bonus over legal actions only.

    Advantages are normalized inside this minibatch (mean 0, std 1, denominator
    std + 1e-8); a minibatch of one decision is left unnormalized.
    """
    log_probs_all = torch.log_softmax(logits, dim=-1)
    log_probs = log_probs_all.gather(1, chosen.view(-1, 1)).squeeze(1)
    probs = log_probs_all.exp()
    # Padding has p = 0 and log p = -inf; fill before multiplying so no NaN reaches backward.
    entropy = -(probs * log_probs_all.masked_fill(~mask, 0.0)).sum(dim=-1)

    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + ADVANTAGE_EPS)
    log_ratio = log_probs - old_log_probs
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon)
    policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
    value_loss = (values - returns).pow(2).mean()
    entropy_mean = entropy.mean()
    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_mean
    with torch.no_grad():
        stats = {
            "policy_loss": float(policy_loss),
            "value_loss": float(value_loss),
            "entropy": float(entropy_mean),
            "approx_kl": float(((ratio - 1) - log_ratio).mean()),
            "clip_fraction": float(((ratio - 1).abs() > clip_epsilon).float().mean()),
        }
    return loss, stats


def sample_index(logits: Tensor | Sequence[float], rng: Random) -> int:
    """Sample from softmax(logits) with one ``rng.random()`` draw (no torch RNG).

    Probabilities are computed in float64 and the first index whose cumulative
    probability exceeds the draw is returned, so the result depends only on
    the logits and the supplied ``random.Random`` state.
    """
    values = logits.detach().to("cpu", torch.float64).reshape(-1).tolist() \
        if isinstance(logits, Tensor) else [float(x) for x in logits]
    if not values:
        raise ValueError("No candidates to sample from")
    if not all(math.isfinite(x) for x in values):
        raise FloatingPointError("PPO action scores are not finite")
    top = max(values)
    weights = [math.exp(x - top) for x in values]
    threshold = rng.random() * math.fsum(weights)
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if threshold < cumulative:
            return index
    return len(weights) - 1
