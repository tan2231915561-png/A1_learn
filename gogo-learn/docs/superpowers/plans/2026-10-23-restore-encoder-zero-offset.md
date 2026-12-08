# Restore encoder zero-offset contract

- [x] Confirm approved ±0.035 rad startup contract and actual missing event.
- [x] Add failing train/play config and runtime guard tests.
- [x] Register isolated corrected tasks and enforce/log actual runtime offsets.
- [x] Pass focused tests and obtain independent review.
- [x] Preserve source checkpoint/report, stop exact current run and account saved updates.
- [x] Resume only remaining budget, verify actual configs/offsets/restoration/updates.
- [x] Open verified TensorBoard and provide full inference command; no scheduled task.

Validation: focused tests passed (36 tests and 6 subtests). Independent review confirmed
the bias enters the existing PD error exactly once and survives resets; the startup
verifier requires actual per-joint distribution evidence.

Handoff: preserved model_59000.pt and reports; stopped only the exact source run's
wrapper/child (98504/80328), verified both exited. Source segment saved 1013 updates;
resume 487 updates from 59000, ending at 59486. Total remains 1500 saved updates.
No scheduled task was created or enabled.

Startup verification passed at 20:12:43+08: actual offsets are 4096 x 12,
min=-0.0349972, max=0.0349988, mean=0.00007025, std=0.0202155 rad;
minimum per-joint std=0.0198950, environment samples differ. All 184 checkpoint
tensors are finite; actor/critic/CENet/AMP parameters updated, optimizer steps
increased, terrain and command curricula restored. Actual env differences are
only encoder bias, startup event, contract marker and log directory.

TensorBoard HTTP tags/scalars passed at 20:13:03+08 (59000..59011), port 6067.
Inference DryRun selects only the corrected run's latest numeric model and the
nominal-zero-offset play task, CPU compute/GPU render; no inference GUI launched.
