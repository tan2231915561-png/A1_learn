# A1 terrain continuation with scheduled checks

User authorization: continue the completed model_25499 for 10000 additional updates, retain AMP, and try increasing velocity reward only after prolonged terrain stagnation. The existing worktree is used; unrelated edits are preserved.

## Design

Keep 4096 environments, 200 columns, 85% complex / 15% flat, AMP task/style 0.9/0.1 and coefficient 0.5. Restore the complete checkpoint, including terrain and command curricula, PPO/CENet optimizers and discriminator. Do not reset terrain levels, add symmetry/airtime rewards, or alter tracking widths. Initial linear/yaw weights are 1.0/0.5. Two optional linear-weight-only profiles use 1.2 and 1.44; yaw stays 0.5.

Reuse the existing paused thread heartbeat a1 with a 30 minute interval. A local monitor reads actual scalar events, saved run metadata and verified process command lines. It never launches evaluation. Compare three consecutive 500-update windows after at least 1500 updates in the current segment. Plateau requires complex mean and BOTH stair-family means each gain less than 0.15 from the first to last window, at least four of six complex families have that small gain, no clearly growing intermediate window, and fewer than 20% of either stair family at levels 8/9 (avoid interpreting top-level recycling as stagnation). Two fresh plateau observations at least 25 minutes and 200 new iterations apart are required. Nonfinite data, missing metrics, stale events, run errors, or termination-fraction increase above 5 percentage points prevent an automatic boost. Each new segment starts a fresh observation period.

On a confirmed plateau, validate and retain the latest checkpoint, stop only the exact current training process, and resume its full state with the next profile. Record the completed saved updates and launch only the remaining portion of the 10000-update budget. At most two boosts, no unbounded loop. An unexpected trainer exit is a failure, not permission to restart. Completion requires exited process, final event and finite final checkpoint. Pause the heartbeat on completion, failure or user stop. Notifications only for a meaningful change, boost, completion, failure or required user action.

The controller keeps a segment ledger and logs every decision. TensorBoard port 6047 follows the active segment; inference resolves numeric checkpoints only within that exact segment. Preserve every model and event file. Report terrain families by their actual names: pyramid_stairs is a central hill (outward motion descends); pyramid_stairs_inv is a central basin (outward motion ascends). Curriculum levels do not constitute measured stair pass rates.

## Execution

- [x] Add regression coverage for isolated linear-weight boosts and monitor decisions, including growing terrain, missing data, pre-event trainer exit, recycling, regressing stability and confirmation spacing; observe failures before implementation.
- [x] Implement only the two reward profiles, monitor, and run-specific launch/TensorBoard/inference helpers. Add both profiles to the shared launch allowlists and terrain collision setup.
- [x] Run focused CPU tests and PowerShell parser/dry-run checks. Review lifecycle guards and budget accounting.
- [x] Verify the original completed run and model_25499; launch the 10000-update continuation with the unmodified base profile.
- [x] Verify saved configuration, restored curricula/AMP, increasing real scalar steps, finite checkpoint and HTTP TensorBoard data.
- [x] Update a1 through the automation tool, activate the 30 minute heartbeat, open TensorBoard and deliver the inference command and monitoring thresholds.

## Launch verification, 2026-10-21

The 27 focused CPU tests passed. The existing IsaacLab environment-configuration tests exited successfully. All five relevant PowerShell scripts parsed; start_segment and infer_latest dry runs selected the intended source/current run, remaining budget, CPU inference device and adjustable limits. Read-only review found two lifecycle issues (intermediate growth and TensorBoard directory-prefix ownership); both were fixed. Reinvoking the TensorBoard helper reused the same verified process.

Segment 00 launched at 01:21:30 Shanghai time, wrapper PID 82416 and actual trainer PID 88592. Run: 2026-10-21_01-21-30_from_model25499_terrain85complex_nohip_numenv4096_amp_tracking100_seg00_10000it_20261021. Source is the original completed previous run's model_25499.pt; expected final label 35498. Logs confirmed exact terrain restoration (4096 environments, saved mean 4.1982) and restored command curriculum. Saved configuration confirmed 200 columns, flat 0.15, both stairs 0.2975 each, boxes/rough 0.085 each and both slopes 0.0425 each. AMP task/style 0.9/0.1, coefficient 0.5, batch 24576 and replay capacity 1000000 remain enabled. Linear/yaw weights are 1.0/0.5 with std 0.5. Hip symmetry and expert initialization are disabled. Replay refills on resume, while the discriminator, normalizer and joint Adam state are restored from the checkpoint.

New model_25500.pt is finite; its AMP update counter advanced from source 5410 to 5412. Real scalar events were observed advancing to 25530. TensorBoard HTTP on 6047 exposed 167 scalar tags for the exact run and increasing iteration steps; the browser open request was queued successfully. Automation a1 was updated through the app tool and its saved state verified ACTIVE at a 30-minute interval with the new experiment prompt. This verifies launch and monitoring, not completion of the 10000 updates or stair pass rates.
