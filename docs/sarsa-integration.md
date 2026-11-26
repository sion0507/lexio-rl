# Spec 4-3 SARSA (#29)

SARSA reuses `training/network.py` merged through PR #38 without changing the scorer or
MC Q implementation. The verified contract is 381 public features, 85 action
features, `encode_observation`, `encode_action`, batched selected-action
`forward`, and legal-candidate `score_actions`. No opponent hands are inputs.
This is the D-80 contract, including raw count inputs, two attention layers,
FFN width 2d and zero dropout.

## Training and Issue #30 reuse

`SarsaTrainer` specializes `TDTrainer`. The TD base inherits MC Q's explicit
options, initialization, epsilon schedule, Adam setup and round/update loop.
Under D-79 the runner supplies `TrainingContext.total_rounds`, including quick
overrides. Epsilon decays over that length times `decay_fraction`, then stays
at `epsilon_end`. The obsolete `planned_rounds` option is removed and rejected
by the inherited MC Q validation. The smoke's actual length is two rounds,
so its 30% decay window is 0.6 rounds; logged epsilon reaches 0.05 after round 1.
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

`sarsa.pt` schema 2 contains online/target weights, optimizer, all replay fields,
Python and Torch RNG state (plus CUDA/MPS RNG on those devices), counters,
options, player count and the run's `total_rounds`. It loads with `weights_only=True`.
Changing the total training length fails before any trainer state is restored,
preventing an epsilon schedule change. Schema 1 lacks the necessary schedule
contract and is explicitly rejected rather than guessed or silently migrated.
Other configuration or schema mismatch also fails. The Spec 3 `CheckpointStore` provides D-77 directory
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
the final checkpoint, and verifies `total_rounds` and the logged epsilon schedule.
Linux CI installs locked CPU Torch explicitly, runs all
tests and the actual quick command, validates artifacts, and uploads smoke
evidence without committing checkpoints or generated results.

All smoke settings are provisional development settings. They mirror the MC Q
smoke settings and add a target interval of two optimizer updates to exercise
synchronization. Q-09 remains open; the Q-18 fixed values are recorded in D-87 (batch 32,
one update per round, target interval 100) and are not these smoke values. No tuning or official performance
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

The earlier stacked implementation passed 332 tests; current integration
verification is recorded in [PR #34 and its CI checks](https://github.com/sion0507/lexio-rl/pull/34/checks).
Regression tests reject both shorter and longer checkpoint run lengths, preserve
exact uninterrupted/resumed snapshots and verify 30%/60% epsilon schedules with
two-round quick and ten-round development contexts.

## Current-main verification (2026-11-23)

With Python 3.13.18 and locked PyTorch 2.15.0+cpu on Windows, the complete
repository suite passes **345 tests** (no skips); the focused SARSA/transition
suite passes **35 tests**. Both trainer-level and actual run-ID interruption
tests retain bitwise-exact restart behavior with the new schedule contract.

The actual 256-dimensional quick run completes two rounds, two optimizer
updates, one target sync and 64 replay entries. It saves schema 2 latest/final
checkpoints with `total_rounds=2`; logged epsilon is approximately 0.05 after
both rounds. Validation checks all four result files, nine curve rows, three
evaluation summaries and nine deal rows. Development mean scores are Random
-4.3333333333, Greedy -5.6666666667 and frozen Smart -11, with zero wins in
these three-round samples. These are execution checks, not performance claims.
The earlier smoke's 82 replay entries and scores used the obsolete schedule
and are not evidence for this integration.

Linux CPU execution evidence is available in the
[integration workflow](https://github.com/sion0507/lexio-rl/actions/runs/45090643118);
the latest head's checks and final CI links are maintained in PR #34.

A fresh Standards/Spec review against Issue #29, Spec 4 section 4 and
D-20/D-58/D-79/D-80 found no remaining blocking discrepancy: next states belong
to the same seat, actual exploratory next actions survive replay, terminal
rewards are normalized once, target parameters remain separate and detached,
sync timing counts optimizer updates, and evaluation uses only public
observations and provided legal actions. Current-main MC Q/scorer/runner code
is unchanged by this PR. Existing nonblocking architecture smells were left
outside this compatibility fix; no new research settings were frozen.

## Dependency

PR #38 (`24-mcq-fixes`) superseded the closed, unmerged PR #36 and merged into
`main` at `1507d8000bfbab3b95eee4122b6d9a5a807134f0`. Current `main` is merged
normally into `29-sarsa-training`, preserving every published SARSA commit and
the runner-level interruption tests. The only merge conflict was obsolete
registry comments; the actual MC Q fixes and D-79/D-80 remain unchanged.
PR #34 now targets `main`; its diff contains only SARSA additions/integration,
with no duplicate MC Q implementation or reverted upstream fixes. No PR #37
performance-pilot code is included. Human review and merge remain the owner's
responsibility; this work does not merge #34 or close Issue #29.
