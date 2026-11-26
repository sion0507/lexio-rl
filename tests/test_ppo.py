"""Spec 4-2 PPO (#28): legal-only policy, per-seat GAE, clipped loss and sampling."""
import math
from random import Random

import pytest

torch = pytest.importorskip("torch")

from lexio_rl import LexioEnv
from lexio_rl.training.network import LexioActionScorer, encode_action, encode_observation
from lexio_rl.training.ppo import (
    gae_by_seat, legal_logits_and_values, ppo_loss, sample_index,
)

LAM = 0.95


def small_model(seed: int = 3) -> LexioActionScorer:
    torch.manual_seed(seed)
    return LexioActionScorer(dim=32, heads=4)


def real_states(count: int = 6, seed: int = 11):
    """Encoded states and legal action features from one real Random-play round."""
    env = LexioEnv()
    obs = env.reset(3, seed=seed)
    rng = Random(seed)
    states, legal_sets = [], []
    while len(states) < count:
        actions = env.legal_actions()
        states.append(encode_observation(obs))
        legal_sets.append(tuple(encode_action(a) for a in actions))
        outcome = env.step(rng.choice(actions))
        if outcome.done:
            obs = env.reset(3, seed=seed + len(states))
        else:
            obs = outcome.observation
    return states, legal_sets


# 1. Batched legal scores match the single-state scorer; padding has zero probability.

def test_batched_logits_and_values_match_single_state_scorer():
    model = small_model()
    states, legal_sets = real_states()
    assert len({len(legal) for legal in legal_sets}) > 1   # the batch really needs padding
    with torch.no_grad():
        logits, mask, values = legal_logits_and_values(model, states, legal_sets)
        for row, (state, legal) in enumerate(zip(states, legal_sets)):
            count = len(legal)
            assert mask[row, :count].all() and not mask[row, count:].any()
            assert torch.allclose(logits[row, :count], model.score_actions(state, list(legal)),
                                  atol=1e-5)
            assert torch.isinf(logits[row, count:]).all() and (logits[row, count:] < 0).all()
            assert torch.allclose(values[row], model.state_value([state])[0], atol=1e-6)
        probs = torch.softmax(logits, dim=-1)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(len(states)))
    assert (probs[~mask] == 0).all()


def test_batched_scoring_rejects_empty_or_mismatched_input():
    model = small_model()
    states, legal_sets = real_states(2)
    with pytest.raises(ValueError):
        legal_logits_and_values(model, states, legal_sets[:1])
    with pytest.raises(ValueError):
        legal_logits_and_values(model, states, [legal_sets[0], ()])


# 2. GAE per seat on own turns only (gamma = 1, V = 0 after the seat's last turn).

def test_gae_hand_computed_two_seats_interleaved():
    # Chronological: A0 B0 A1 B1(last) A2(last). Seat A ends the round.
    seats = [0, 1, 0, 1, 0]
    last = [False, False, False, True, True]
    rewards = [0.0, 0.0, 0.0, -0.25, 0.5]
    values = [0.1, -0.2, 0.3, 0.05, 0.4]
    adv, ret = gae_by_seat(seats, last, rewards, values, LAM)
    # Seat A: A2 delta = 0.5 - 0.4; A1 delta = 0 + 0.4 - 0.3; A0 delta = 0 + 0.3 - 0.1
    a2 = 0.5 - 0.4
    a1 = (0.4 - 0.3) + LAM * a2
    a0 = (0.3 - 0.1) + LAM * a1
    # Seat B: B1 (last, another seat finished) delta = -0.25 - 0.05; B0 delta = 0.05 + 0.2
    b1 = -0.25 - 0.05
    b0 = (0.05 + 0.2) + LAM * b1
    expected = torch.tensor([a0, b0, a1, b1, a2])
    assert torch.allclose(adv, expected, atol=1e-6)
    assert torch.allclose(ret, expected + torch.tensor(values), atol=1e-6)


def test_gae_equals_monte_carlo_return_when_lambda_is_one():
    seats = [0, 1, 2, 0, 1, 2]
    last = [False, False, False, True, True, True]
    rewards = [0, 0, 0, 0.3, -0.1, -0.2]
    values = [0.7, -0.4, 0.2, 0.1, 0.9, -0.5]
    _, ret = gae_by_seat(seats, last, rewards, values, 1.0)
    # gamma = lambda = 1 -> every decision's return is its seat's final reward.
    assert torch.allclose(ret, torch.tensor([0.3, -0.1, -0.2, 0.3, -0.1, -0.2]), atol=1e-6)


def test_gae_on_a_real_round_matches_an_independent_per_seat_recursion():
    env = LexioEnv()
    obs = env.reset(3, seed=5)
    rng = Random(5)
    seats = []
    while True:
        seats.append(obs.seat)
        outcome = env.step(rng.choice(env.legal_actions()))
        if outcome.done:
            break
        obs = outcome.observation
    final = {seat: i for i, seat in enumerate(seats)}
    last = [final[seat] == i for i, seat in enumerate(seats)]
    rewards = [outcome.rewards[seat] if flag else 0.0 for seat, flag in zip(seats, last)]
    values = [math.sin(i) / 3 for i in range(len(seats))]
    adv, _ = gae_by_seat(seats, last, rewards, values, LAM)

    expected = [0.0] * len(seats)
    for seat in set(seats):
        own = [i for i, s in enumerate(seats) if s == seat]
        running = 0.0
        for position in reversed(range(len(own))):
            i = own[position]
            next_value = values[own[position + 1]] if position + 1 < len(own) else 0.0
            running = rewards[i] + next_value - values[i] + LAM * running
            expected[i] = running
    assert torch.allclose(adv, torch.tensor(expected), atol=1e-6)
    assert sum(last) == 3 and seats[-1] in final   # each seat ends once, one of them finished


def test_gae_does_not_link_rounds_and_rejects_unterminated_seats():
    # Two rounds back to back: round 1 last flags stop bootstrapping into round 2.
    seats = [0, 1, 0, 1]
    last = [True, True, True, True]
    adv, _ = gae_by_seat(seats, last, [1.0, -1.0, 0.5, -0.5], [0.0, 0.0, 0.0, 0.0], LAM)
    assert torch.allclose(adv, torch.tensor([1.0, -1.0, 0.5, -0.5]))
    with pytest.raises(ValueError, match="not marked last"):
        gae_by_seat([0, 1], [False, True], [0.0, 1.0], [0.0, 0.0], LAM)
    with pytest.raises(ValueError):
        gae_by_seat([0], [True], [0.0], [0.0, 1.0], LAM)


# 3. Entropy and log-probabilities over legal actions only.

def loss_inputs(logits, mask, chosen, **overrides):
    size = logits.shape[0]
    inputs = dict(
        logits=logits, mask=mask, chosen=torch.tensor(chosen),
        old_log_probs=torch.log_softmax(logits, -1).gather(1, torch.tensor(chosen).view(-1, 1)).squeeze(1).detach(),
        advantages=torch.linspace(-1.0, 1.0, size), returns=torch.zeros(size),
        values=torch.zeros(size),
    )
    inputs.update(overrides)
    return inputs


def test_entropy_ignores_padding_and_a_single_legal_action_has_zero_entropy():
    inf = float("-inf")
    logits = torch.tensor([[2.0, inf, inf], [0.0, 1.0, inf], [0.5, -0.5, 1.5]])
    mask = torch.isfinite(logits)
    _, stats = ppo_loss(**loss_inputs(logits, mask, [0, 1, 2]), clip_epsilon=0.2,
                        value_coef=0.0, entropy_coef=0.0)
    p2 = torch.softmax(torch.tensor([0.0, 1.0]), -1)
    p3 = torch.softmax(torch.tensor([0.5, -0.5, 1.5]), -1)
    expected = (0.0 - (p2 * p2.log()).sum() - (p3 * p3.log()).sum()) / 3
    assert stats["entropy"] == pytest.approx(float(expected), rel=1e-6)
    single = torch.log_softmax(logits[:1], -1)[0, 0]
    assert float(single) == 0.0


def test_padding_never_produces_nan_gradients():
    inf = float("-inf")
    raw = torch.tensor([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]], requires_grad=True)
    mask = torch.tensor([[True, False, False], [True, True, False]])
    logits = raw.masked_fill(~mask, inf)
    loss, _ = ppo_loss(**loss_inputs(logits, mask, [0, 1]), clip_epsilon=0.2,
                       value_coef=0.5, entropy_coef=0.1)
    loss.backward()
    assert torch.isfinite(raw.grad).all()
    assert (raw.grad[~mask] == 0).all()


# 4. Clipped objective, ratio at theta_old and per-minibatch advantage normalization.

def test_first_minibatch_ratio_is_one_and_objective_is_minus_mean_normalized_advantage():
    logits = torch.tensor([[0.3, -0.2], [1.0, 0.0], [0.0, 0.5], [0.2, 0.1]])
    mask = torch.ones_like(logits, dtype=torch.bool)
    adv = torch.tensor([1.0, -2.0, 0.5, 3.0])
    _, stats = ppo_loss(**loss_inputs(logits, mask, [0, 1, 1, 0], advantages=adv),
                        clip_epsilon=0.2, value_coef=0.0, entropy_coef=0.0)
    normalized = (adv - adv.mean()) / (adv.std() + 1e-8)
    assert stats["policy_loss"] == pytest.approx(float(-normalized.mean()), abs=1e-7)
    assert stats["approx_kl"] == pytest.approx(0.0, abs=1e-7)
    assert stats["clip_fraction"] == 0.0


def test_clipped_objective_matches_manual_formula():
    logits = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    mask = torch.ones_like(logits, dtype=torch.bool)
    # log pi_new(a) = log 0.5; choose old log-probs so the ratios are 1.5, 0.5, 1.1.
    ratios = torch.tensor([1.5, 0.5, 1.1])
    old = torch.log(torch.tensor(0.5)) - ratios.log()
    adv = torch.tensor([1.0, 1.0, -2.0])
    loss, stats = ppo_loss(**loss_inputs(logits, mask, [0, 1, 0], old_log_probs=old,
                                         advantages=adv, returns=torch.tensor([1.0, 0.0, -1.0])),
                           clip_epsilon=0.2, value_coef=0.5, entropy_coef=0.0)
    a = (adv - adv.mean()) / (adv.std() + 1e-8)
    clipped = ratios.clamp(0.8, 1.2)
    policy = -torch.min(ratios * a, clipped * a).mean()
    value = (torch.zeros(3) - torch.tensor([1.0, 0.0, -1.0])).pow(2).mean()
    assert float(loss) == pytest.approx(float(policy + 0.5 * value), rel=1e-6)
    assert stats["clip_fraction"] == pytest.approx(2 / 3)


def test_single_decision_minibatch_is_not_normalized():
    logits = torch.tensor([[0.0, 1.0]])
    mask = torch.ones_like(logits, dtype=torch.bool)
    _, stats = ppo_loss(**loss_inputs(logits, mask, [1], advantages=torch.tensor([2.5])),
                        clip_epsilon=0.2, value_coef=0.0, entropy_coef=0.0)
    assert stats["policy_loss"] == pytest.approx(-2.5)


# 5. Coefficients act on the intended terms.

def test_entropy_and_value_coefficients_change_the_right_gradients():
    model = small_model()
    states, legal_sets = real_states(4)

    def grads(value_coef, entropy_coef):
        model.zero_grad(set_to_none=True)
        logits, mask, values = legal_logits_and_values(model, states, legal_sets)
        chosen = [0] * len(states)
        loss, _ = ppo_loss(**loss_inputs(logits, mask, chosen, values=values,
                                         returns=torch.ones(len(states)),
                                         old_log_probs=torch.log_softmax(logits, -1)[:, 0].detach()),
                           clip_epsilon=0.2, value_coef=value_coef, entropy_coef=entropy_coef)
        loss.backward()
        return {name: p.grad.clone() if p.grad is not None else torch.zeros_like(p)
                for name, p in model.named_parameters()}

    base = grads(0.0, 0.0)
    assert torch.count_nonzero(base["value_head.weight"]) == 0   # policy loss never reaches V
    with_value = grads(0.5, 0.0)
    assert torch.count_nonzero(with_value["value_head.weight"]) > 0
    assert torch.allclose(with_value["action_mlp.0.weight"], base["action_mlp.0.weight"])
    with_entropy = grads(0.0, 0.1)
    assert not torch.allclose(with_entropy["action_mlp.0.weight"], base["action_mlp.0.weight"])


# 6. Sampling uses the supplied random.Random only.

def test_sampling_is_reproducible_uses_one_draw_and_no_torch_rng():
    logits = torch.tensor([0.2, -1.0, 1.3, 0.0])
    torch_state = torch.get_rng_state()
    first = [sample_index(logits, Random(42)) for _ in range(3)]
    assert len(set(first)) == 1
    rng, twin = Random(9), Random(9)
    sample_index(logits, rng)
    twin.random()
    assert rng.getstate() == twin.getstate()
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_sampling_frequencies_follow_the_softmax():
    logits = torch.tensor([0.0, math.log(2.0), math.log(7.0)])  # p = 0.1, 0.2, 0.7
    rng = Random(0)
    draws = 20_000
    counts = [0, 0, 0]
    for _ in range(draws):
        counts[sample_index(logits, rng)] += 1
    for count, p in zip(counts, (0.1, 0.2, 0.7)):
        assert abs(count / draws - p) < 4 * math.sqrt(p * (1 - p) / draws)


def test_sampling_rejects_nonfinite_or_empty_scores():
    with pytest.raises(FloatingPointError):
        sample_index(torch.tensor([0.0, float("nan")]), Random(0))
    with pytest.raises(ValueError):
        sample_index([], Random(0))


# 7. Hidden opponent tiles never change the policy or value.

def test_hidden_opponent_hands_do_not_change_logits_or_values():
    env = LexioEnv()
    obs = env.reset(3, seed=21)
    rng = Random(21)
    for _ in range(4):
        obs = env.step(rng.choice(env.legal_actions())).observation
    me = obs.seat
    hands = [list(hand) for hand in env.true_hands()]
    others = [seat for seat in range(3) if seat != me]
    hands[others[0]][0], hands[others[1]][0] = hands[others[1]][0], hands[others[0]][0]
    other = LexioEnv.from_sample(env.public_history(), hands)
    assert other.true_hands() != env.true_hands()
    legal = [tuple(map(encode_action, env.legal_actions()))]
    model = small_model()
    with torch.no_grad():
        a = legal_logits_and_values(model, [encode_observation(obs)], legal)
        b = legal_logits_and_values(model, [encode_observation(other.observe())], legal)
    for left, right in zip(a, b):
        assert torch.equal(left, right)
