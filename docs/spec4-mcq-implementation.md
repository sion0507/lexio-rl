# Spec 4 / MC Q — integration notes (Issue #24)

This draft is branched from `spec3-experiment-runner`, **not** from `main`.
No Spec 1 game rules, Spec 2 agents, or Spec 3 runner internals are changed,
except a single lazy trainer registration and one smoke-test run-list entry.

## Implemented
- `LexioActionScorer`: shared state/action encoder for PPO and all Q methods;
  tile-set attention, public-information MLP, action-feature MLP, dot-product
  scores for legal actions only, and a value head for PPO.
- `MonteCarloQTrainer`: one network plays all seats, epsilon-greedy collection,
  separate trajectories per seat, terminal settlement reward applied to every
  decision of that seat, FIFO replay buffer and MSE/Adam updates.
- Greedy evaluation Agent; save/load of model, optimizer, buffer, RNG and counters.
- `mc-q-smoke.toml` and `S1-MCQ-smoke-s0` for short integration testing.
- Target-shape, return-target, self-play and checkpoint regression tests.

## Integration gates (do not merge prematurely)
1. **PyTorch dependency:** `pyproject.toml` and `uv.lock` have NOT been
   modified here. They must be updated **together**, with a compatible PyTorch
   wheel for Python 3.13 across macOS, Linux and Windows. The existing
   `uv sync --locked` does not install PyTorch. The test module skips when
   PyTorch is absent. This is an explicit blocker, not evidence of test success.
2. **PPO owner:** confirm PPO uses `training.network.LexioActionScorer` as
   the identical common network, or agree on a shared replacement *before*
   applying this branch.
3. **Spec 2:** evaluation harness PR #21 remains separate, and the Smart
   opponent is not frozen. Training code can be reviewed; fair tuning and
   research results must wait until Smart is frozen.
4. **Q-09 and Q-18:** numbers in the smoke config are development defaults,
   not finalized training lengths or shared hyperparameters. Pre-register
   final values before the 40 tuning runs.
5. **Full testing:** run the repository's tests on the combined Spec 2/3/4
   integration branch; the isolated synthetic test is not a substitute.

## Developer smoke on a branch with Spec 3 integrated

First, using a Python 3.13 environment, obtain PyTorch compatible with your
platform and update the project dependency lockfile once the team agrees.
Then run:

```sh
uv sync --locked
uv run --locked pytest
uv run --locked python -m lexio_rl.experiments run S1-MCQ-smoke-s0 --quick
```

Until the lockfile is updated, an **unlocked local-only** smoke test can use
`uv sync --locked`, followed by `uv pip install torch` and
`uv run --no-sync pytest tests/test_mc_q.py`. Do not use such an environment
as the final research dependency specification.

Quick mode stores data under `runs/quick/`; the Spec 3 fake evaluator may
be used while Spec 2 is unavailable. **Fake evaluation scores are not
research results.** After Spec 2 is integrated, run a real evaluator smoke.

## Review footprint
New files:
- `src/lexio_rl/training/__init__.py`
- `src/lexio_rl/training/network.py`
- `src/lexio_rl/training/mc_q.py`
- `tests/test_mc_q.py`
- `configs/mc-q-smoke.toml`

Small additive edits:
- `src/lexio_rl/experiments/registry.py`: one `mc_q` entry
- `experiments/runs.csv`: one quick run entry

Not changed: environment, action rules, opponent logic, evaluation algorithm,
Smart freeze gate, experiment runner implementation, production configurations.
