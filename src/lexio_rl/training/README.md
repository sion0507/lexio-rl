# Spec 4-1: shared scorer + Monte Carlo Q

This branch ports Issue #24 onto the **current main branch** after Spec 2 and 3
were merged, and leaves the existing game, SmartD-v1 and runner logic untouched.

## Shared neural-network contract for PPO, SARSA and Q-learning

`training/network.py` provides:

- `encode_observation(obs) -> (hand_ids, public_tensor)`. `hand_ids` is a
  length-1 to length-12 integer vector of *own tiles only*, `public_tensor`
  is a 381-dimensional float32 vector of the environment's observable fields.
- `encode_action(action) -> Tensor` returns an 85-dimensional float32 vector.
- `LexioActionScorer(dim=256, heads=4)` contains the 2-layer tile-set attention
  state encoder and action encoder for all four algorithms.
- `model.score_actions(state, list_of_legal_action_tensors) -> scores`: score
  each legal action, variable-length list supported. Pass its scores as PPO
  logits into softmax over legal actions, or use argmax for Q-based agents.
- `model(states, actions) -> Tensor[batch]`: predict selected-action Q scores.
- `model.state_embedding(states) -> Tensor[batch, dim]` and
  `model.state_value(states) -> Tensor[batch]` support the PPO value head.

All players should use *identical model dimensions and architecture*, reward
normalization and decision features. The model never receives hidden hands.

## MC Q API and experiment integration

`MonteCarloQTrainer(context)` implements Spec 3's Trainer contract:
`train(num_rounds)`, `save(directory)`, `load(directory)`,
`agent_factory()`. Each three-player self-play round uses one model across
three seats; each seat's every action gets that seat's terminal normalized
reward. The training target is **not** an incremental reward, and no target
network is required for MC Q. Replay is recent-decision FIFO, update is MSE
on sampled decisions.

Use `configs/mc-q-smoke.toml` and
`SMOKE-mc-q-smoke-s0` *for integration only*. The settings in that file are
not pre-registered Q-09 / Q-18 research settings.

On macOS Apple Silicon:
```sh
uv sync --locked --extra cpu
uv run --locked --extra cpu pytest -q
uv run --locked --extra cpu python -m lexio_rl.experiments run SMOKE-mc-q-smoke-s0 --quick --fresh
```

On a Linux or Windows CPU machine, the same `cpu` extra uses the official
PyTorch CPU wheel. NVIDIA machines can use `--extra cu132` (driver support
required). Without either extra, the lightweight rule engine can install
without PyTorch; MC Q cannot run.

## Acceptance / safety

- Do not merge until `uv.lock` includes PyTorch 2.15 and the CPU CI test
  passes. No part of this branch modifies `main` until reviewed/merged.
- Spec 2 must be the approved, frozen SmartD-v1; train/evaluate against its
  **real** evaluation harness, not Spec 3's fake evaluator.
- Compare a resumed 1+1 round run against an uninterrupted 2-round run.
  Save model, optimizer, replay buffer, Python/Torch RNG and exploration
  progress, not just network weights.
- PPO/SARSA/Q-learning owners should confirm this network API before using it.
- Final Q-method hyperparameters, planned rounds and seed count must be
  fixed in decisions before full tuning. This smoke test is **not** a
  statistical performance estimate.

## GitHub CI verification

The integration workflow `.github/workflows/mcq-integration.yml` validates
Python 3.13 with the frozen SmartD-v1 harness on pull requests to and pushes
on `main`. It installs from the committed `uv.lock` with `uv sync --locked`
(fails if the lockfile is stale, D-53), never regenerates or commits it, and
runs the complete repository tests and a real two-round MC Q smoke.

The epsilon schedule decays over `decay_fraction` of the run's own
`total_rounds`, which the Spec 3 runner passes in `TrainingContext`; there is
no separate `planned_rounds` trainer option (D-79).

## PPO (Spec 4-2)

`training/ppo.py` adds `PPOTrainer` (registered as `ppo`) on the same
`LexioActionScorer`: softmax over `score_actions` of the legal actions and the
linear `value_head` on the shared state embedding. It does not subclass the
MC Q or TD trainers. The trainer's evaluation agent is argmax (`PPO-argmax`, main
result, D-89); `PPOSampleEvaluator` (`ppo_sample`) evaluates a PPO final
checkpoint by sampling for the secondary result. Details, tests and commands:
[docs/ppo-integration.md](../../../docs/ppo-integration.md); decisions D-82 to D-85, D-88 (value_coef) and D-89 (evaluation).

## Belief levels (Spec 5, #41~#44)

MC Q, SARSA and Q-learning take `belief_level` in `[trainer_options]`: `none` (default, exactly
stage 1, D-99), `b1` (rule features, D-98), `b2` (B1 + classifier output, D-102) or `oracle`
(actual opponent hands, D-101). The belief vector follows the 381 public features into the same
public MLP; the policy stores the input it saw at collection time (D-99).

- Every stage-2 run sets `oracle_reference = "<S2-Oracle seed 1 run ID>"` and lists that run in
  `depends_on`, except the S2-Oracle seed 1 run itself (D-101).
- `b1` and `b2` also set `belief_selfplay_deals`; `b2` sets `belief_learning_rate`,
  `belief_batch_size`, `belief_buffer_capacity` and optionally `belief_warmup_rounds` (D-102).
- The final evaluation adds `phase.csv` (all stage-2 runs, D-100) and `belief.csv` (B1/B2).
- Smoke rows: `SMOKE-s2-oracle-smoke-s1` first, then `SMOKE-s2-b1-smoke-s0` and
  `SMOKE-s2-b2-smoke-s0` (`run <ID> --quick`). These configs are not research settings (#48).
- S2-B0 (`trainer = "b0_probe"`, D-107): `depends_on` = the seed's stage-1 B0 run and the
  S2-Oracle seed 1 run. The B0 policy is rebuilt by its own stage-1 trainer and frozen; a linear
  probe learns owner probabilities for `total_rounds` self-play rounds, then the unchanged B0 agent
  is evaluated again and the hook writes `phase.csv` and `probe.csv`. The run list check requires
  the B0 run's seed and its `num_players`/opponents/`final_deals` (official and quick). Smoke: `SMOKE-s2-b0-smoke-s0`.
