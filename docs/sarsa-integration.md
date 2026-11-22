# Spec 4-3 SARSA (#29)

SARSA reuses `training/network.py` from PR #36 without changing the scorer or
MC Q implementation. The verified contract is 381 public features, 85 action
features, `encode_observation`, `encode_action`, batched selected-action
`forward`, and legal-candidate `score_actions`. No opponent hands are inputs.

## Training and Issue #30 reuse

`SarsaTrainer` specializes `TDTrainer`. The TD base inherits MC Q's explicit
options, initialization, epsilon schedule, Adam setup and round/update loop.
Replay follows MC Q's bounded FIFO and uniform sampling without replacement
(a batch may be smaller than configured while the buffer fills).

Collection records actual chronological behavior decisions, then uses the
existing `build_sarsa_transitions` helper to link consecutive decisions by the
same seat. Encoded replay retains the next legal actions for Issue #30.
Every seat's final action is terminal even when another seat ends the round.
The terminal reward comes directly from `step().rewards`, already normalized.

`SarsaTrainer._targets` batches only the recorded next actions through the
separate, frozen target scorer under `no_grad`; gamma is 1. Terminal samples
never call the target scorer. Issue #30 can subclass `TDTrainer` and supply
legal-action maximum targets through `_targets`, retaining collection, FIFO,
optimizer updates, target synchronization and checkpoint handling. Use its own
`checkpoint_file` and greedy agent name. Q-learning is not registered here.

Target synchronization occurs **after** each configured number of optimizer
updates. The initial copy does not count as a synchronization. `train(n)` adds
rounds to existing state and reports loss, epsilon, replay size, decisions,
rounds, optimizer steps and target sync count.

## Persistence and verification

`sarsa.pt` schema 1 contains online/target weights, optimizer, all replay fields,
Python and Torch RNG state (plus CUDA/MPS RNG on those devices), counters,
options and player count. It loads with `weights_only=True`. Configuration or
schema mismatch fails. The Spec 3 `CheckpointStore` provides D-77 directory
recovery; trainer writes use an atomic temporary-file replacement.

CPU restart tests compare a four-round uninterrupted run to two rounds,
save/load in a fresh trainer, and two more rounds. They compare the complete
saved snapshot bit for bit, including optimizer tensors, replay, both RNGs,
target schedule and subsequent exploratory/greedy behavior. Cross-device
bitwise reproducibility is not claimed.

```sh
uv sync --locked --extra cpu
uv run --locked --extra cpu pytest -q
uv run --locked --extra cpu python -m lexio_rl.experiments run SMOKE-sarsa-smoke-s0 --quick --fresh
uv run --locked --extra cpu python scripts/verify_sarsa_smoke.py
```

The quick run uses the real 256-dimensional shared scorer and frozen Spec 2
Random/Greedy/Smart harness. It produces `meta.json`, nine `curve.csv` rows
(rounds 0/1/2 × opponents), three `eval.csv` summaries, nine deal rows, and
resumable latest/final checkpoints under `runs/quick/`. The validator recomputes
summary scores, standard deviations and win rates from the deal rows and loads
the final checkpoint. Linux CI installs locked CPU Torch explicitly, runs all
tests and the actual quick command, validates artifacts, and uploads smoke
evidence without committing checkpoints or generated results.

All smoke settings are provisional development settings. They mirror the MC Q
smoke settings and add a target interval of two optimizer updates to exercise
synchronization. Q-09/Q-18 remain open; no tuning or official performance
comparison is performed. Quick outputs stay outside official aggregates.

## End-to-end interrupted-run verification

Beyond the trainer-only `4 = 2 + checkpoint + 2` test, the integration test
`test_spec3_run_id_recovers_sarsa_after_interruption` exercises **the actual
Spec 3 CLI runner and CheckpointStore** in two isolated quick-mode run IDs with
identical configurations and seeds. It completes an uninterrupted four-round
reference run; for the second run it raises `KeyboardInterrupt` after the
two-round checkpoint, verifies `interrupted` metadata and `latest/sarsa.pt`,
then resumes **without `--fresh`** via the same run ID.

The test verifies the resumed runner's `resumed` metadata, all online/target
weights, optimizer tensors, replay transitions, RNG states and counters against
the uninterrupted final checkpoint bit for bit. It also checks identical
training curves and final real-harness evaluation scores (excluding
non-deterministic wall-clock decision timing). The temporary quick results are
never included in official tuning aggregates. This covers the runner-level
interruption/restart criterion in Issue #29, not only `SarsaTrainer.load`.

Verification: [SARSA CPU CI, 332 passed](https://github.com/sion0507/lexio-rl/actions/runs/45008899117).

## Dependency

PR #34 is stacked on `24-mcq-main-integration` while PR #36 remains unmerged.
The existing two SARSA commits are preserved through a merge, not a rebase.
No PR #37 performance-pilot code is included. Once the owner merges #36,
merge current `main` into `29-sarsa-training`, retarget #34 to `main`, and
inspect the diff for duplicate MC Q changes before owner review/merge.
