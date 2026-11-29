"""Spec 6 (#61): B3 conditional VAE, Gumbel top-k sampler, sample features, PPO wiring."""
from dataclasses import replace
from random import Random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lexio_rl._tiles import CLOUD_THREE
from lexio_rl.agents import SmartAgent
from lexio_rl.belief import floor_combination, true_owners, unseen_tiles
from lexio_rl.environment import LexioEnv
from lexio_rl.evaluation import evaluate, evaluation_deal
from lexio_rl.training.b2 import ClassifierInput, masked_log_probabilities
from lexio_rl.training.b3 import (
    B3_FEATURE_DIM, LATENT_DIM, ConditionalVAE, b3_features, best_rank_keys, frequency_probabilities,
    gumbel_top_k_owners, sampler_constraints,
)
from lexio_rl.training.belief_input import B3Encoder, StateEncoder
from lexio_rl.training.ppo import PPOTrainer
from test_ppo_belief import B2_OPTIONS, REFERENCE, oracle_checkpoint
from test_ppo_trainer import ppo_context

B3_OPTIONS = {**B2_OPTIONS, "vae_learning_rate": 1e-3, "vae_kl_weight": 1.0}


def mid_round(deal_id=3, plies=7):
    """A three-player decision a few plays in (the floor is usually open)."""
    env = LexioEnv()
    observation = env.reset(3, hands=evaluation_deal(deal_id))
    rng = Random(deal_id)
    for _ in range(plies):
        result = env.step(SmartAgent().select_action(observation, env.legal_actions(), rng))
        observation = result.observation
    return env, observation


def test_gumbel_top_k_matches_counts_keeps_known_tiles_out_and_pins_cloud_three():
    env, observation = mid_round(deal_id=0, plies=0)
    observation = env.observe()
    history = env.public_history()
    unseen = unseen_tiles(observation).astype(bool)
    counts, fixed = sampler_constraints(observation, history)
    log_p = torch.log(torch.full((60, 4), 0.5)).expand(16, -1, -1)
    owners = gumbel_top_k_owners(log_p, unseen, counts, fixed, torch.Generator().manual_seed(0))
    assert owners.shape == (16, 60)
    assert (owners[:, ~unseen] == -1).all() and (owners[:, unseen] >= 0).all()
    for slot, count in enumerate(counts):
        assert ((owners == slot).sum(axis=1) == count).all()
    if fixed:
        (tile, slot), = fixed.items()
        assert tile == CLOUD_THREE and (owners[:, tile] == slot).all()
    again = gumbel_top_k_owners(log_p, unseen, counts, fixed, torch.Generator().manual_seed(0))
    assert np.array_equal(owners, again)


def test_gumbel_top_k_follows_confident_probabilities():
    _, observation = mid_round()
    unseen = unseen_tiles(observation).astype(bool)
    counts = [int(c) for c in observation.opponent_remaining_counts[:2]]
    tiles = np.flatnonzero(unseen)
    target = np.full(60, -1)
    target[tiles[: counts[0]]] = 0
    target[tiles[counts[0]:]] = 1
    probabilities = np.full((60, 4), 1e-9)
    probabilities[tiles, target[tiles]] = 1.0
    owners = gumbel_top_k_owners(torch.log(torch.tensor(probabilities)), unseen, counts, {},
                                 torch.Generator().manual_seed(1))
    assert np.array_equal(owners[0], target)


def test_vae_loss_is_finite_masked_and_learns_a_fixed_batch():
    torch.manual_seed(0)
    vae = ConditionalVAE()
    samples, owners_list = [], []
    for deal in range(6):
        env, observation = mid_round(deal_id=deal)
        samples.append(ClassifierInput.build(observation, env.public_history()))
        owners_list.append(torch.from_numpy(true_owners(observation, env.true_hands())))
    inputs = torch.stack([s.inputs for s in samples])
    unseen = torch.stack([s.unseen for s in samples])
    seats = torch.stack([s.seats for s in samples])
    owners = torch.stack(owners_list)
    optimizer = torch.optim.Adam(vae.parameters(), lr=3e-3)
    first = None
    for step in range(150):
        loss, reconstruction, kl = vae.loss(inputs, unseen, seats, owners, 1.0, torch.randn(6, LATENT_DIM))
        assert torch.isfinite(loss) and kl >= -1e-6      # KL >= 0 up to float rounding
        first = reconstruction.item() if first is None else first
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert reconstruction.item() < 0.5 * first
    log_p = vae.sample_log_probabilities(inputs[0], seats[0], torch.randn(5, LATENT_DIM))
    assert log_p.shape == (5, 60, 4) and torch.isinf(log_p[:, :, 2:]).all()     # 3 players: slots 2, 3 absent


def test_features_of_the_true_assignment_are_exact():
    env, observation = mid_round()
    owners = np.repeat(true_owners(observation, env.true_hands())[None], 4, axis=0)
    features = b3_features(observation, owners)
    assert features.shape == (B3_FEATURE_DIM,)
    hands = [env.true_hands()[(observation.seat + 1 + j) % 3] for j in range(2)]
    floor = floor_combination(observation)
    mine = best_rank_keys(tuple(np.flatnonzero(observation.hand).tolist()), 9)
    for j, hand in enumerate(hands):
        best = best_rank_keys(tuple(hand), 9)
        expected = 0.0 if floor is None else float(len(floor.tiles) in best and best[len(floor.tiles)] > floor.rank_key)
        assert features[j] == expected
        for i, size in enumerate((1, 2, 3, 5)):
            assert features[4 + 4 * j + i] == float(size in mine and size in best and best[size] > mine[size])
        assert features[20 + 2 * j: 22 + 2 * j].tolist() == [any(4 <= t < 8 for t in hand), any(t < 4 for t in hand)]
        counts = np.bincount(np.asarray(hand) // 4, minlength=15)
        assert np.array_equal(features[28 + 15 * j: 43 + 15 * j], counts)
    assert not features[88:].any()                                          # variance 0, missing slots 0
    probabilities = frequency_probabilities(observation, owners)
    assert np.allclose(probabilities[owners[0] >= 0, :2].sum(axis=1), 1.0)


def b3_context(tmp_path, **extra):
    base = ppo_context(tmp_path, belief_level="b3", belief_selfplay_deals=1, oracle_reference=REFERENCE,
                       **B3_OPTIONS, **extra)
    return replace(base, dependency_checkpoints={REFERENCE: oracle_checkpoint(tmp_path)})


def test_ppo_b3_trains_resumes_and_evaluates_with_the_harness_rng(tmp_path):
    trainer = PPOTrainer(b3_context(tmp_path))
    assert isinstance(trainer.belief, B3Encoder)
    assert trainer.belief.dim == StateEncoder("b2").dim + B3_FEATURE_DIM
    summary = trainer.train(2)
    assert trainer.b3.updates > 0 and np.isfinite(summary.get("b3_vae_loss", 0.0))
    trainer.save(tmp_path / "ckpt")
    resumed = PPOTrainer(b3_context(tmp_path))
    resumed.load(tmp_path / "ckpt")
    for a, b in zip(trainer.b3.vae.state_dict().values(), resumed.b3.vae.state_dict().values()):
        assert torch.equal(a.cpu(), b.cpu())
    assert torch.equal(trainer.b3.noise.get_state(), resumed.b3.noise.get_state())

    agent = trainer.agent_factory()()
    assert agent.name == "PPO-argmax-B3" and agent.wants_public_history
    env, observation = mid_round()
    legal = env.legal_actions()
    picks = {agent.select_action(observation, legal, Random(5), public_history=env.public_history())
             for _ in range(3)}
    assert len(picks) == 1                                                  # same harness stream, same choice

    hook = trainer.final_evaluation_hook()
    evaluate(trainer.agent_factory(), [SmartAgent], tmp_path / "eval", num_deals=1, observer=hook.observe)
    hook.write(tmp_path / "eval")
    sources = {line.split(",")[2] for line in (tmp_path / "eval" / "belief.csv").read_text().splitlines()[1:]}
    assert sources == {"b1_baseline", "b2_classifier", "b3_vae"}


def test_only_ppo_wires_b3(tmp_path):
    from lexio_rl.training.mc_q import MonteCarloQTrainer
    from test_belief_training import small_context

    base = small_context(tmp_path)
    with pytest.raises(ValueError, match="only wired into the PPO trainer"):
        MonteCarloQTrainer(replace(base, options=dict(
            base.options, belief_level="b3", belief_selfplay_deals=1, oracle_reference=REFERENCE, **B3_OPTIONS),
            dependency_checkpoints={REFERENCE: oracle_checkpoint(tmp_path)}))


def test_kl_warm_up_ramps_linearly_over_the_set_share_of_the_run(tmp_path):
    trainer = PPOTrainer(b3_context(tmp_path, vae_kl_anneal_fraction=0.25))
    assert trainer.b3.kl_scale(0, 1000) == 0.0
    assert trainer.b3.kl_scale(125, 1000) == 0.5
    assert trainer.b3.kl_scale(250, 1000) == trainer.b3.kl_scale(900, 1000) == 1.0
    assert PPOTrainer(b3_context(tmp_path / "plain")).b3.kl_scale(0, 1000) == 1.0
