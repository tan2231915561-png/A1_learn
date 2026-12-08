# Go2 velocity tracking and removal of hip posture symmetry

> Execute inline against the existing managed worktree. The user has approved the behavior and a 1500-iteration restart; do not include unrelated existing changes.

**Goal:** Restart the original approved model_24000 with 85% complex terrain, Go2-equivalent velocity tracking, no hip-abduction symmetry reward, and AMP enabled.

**Architecture:** Add the `terrain_go2_tracking_no_hip` reward profile based on the current terrain profile, changing only linear tracking to weight 1.0 and X/Y widths 0.5 and yaw tracking to weight 0.5 and width 0.5. Remove the unconditional hip-abduction symmetry reward from the terrain continuation task. Keep the other task rewards and model architecture intact. Preserve all original checkpoint learning state except terrain curriculum state, which must restart at levels 0..2 because the terrain composition changes. The source checkpoint is immutable.

**Tech Stack:** Python, IsaacLab, RSL-RL, PowerShell, TensorBoard.

## Approved run

- Original checkpoint: logs/rsl_rl/gogo_a1_pace_dreamwaq_amp_continuation_v0/2026-10-17_23-40-09_from_model22791_terrain95flat_stability_yawhold_task09_amp01_resetopt_10000it_20261017/model_24000.pt.
- 4096 environments, 24 rollout steps, 200 terrain columns, 15% flat and 85% complex terrain using the existing six-family relative proportions.
- AMP on: task/AMP 0.9/0.1, AMP coefficient 0.5, batch 24576, replay capacity 1000000; restore the original discriminator and learning states.
- 1500 iterations, expected final model_25499.pt. Seed 42. Expert-state initialization remains disabled.
- Preserve the existing fast diagnostics and fast history buffers. Keep command sampling and curriculum behavior unchanged.
- Cleanup request: provide metadata inventory and manual cleanup instructions. No checkpoint deletion or move has been authorized.

## Tasks

- [x] Update existing terrain configuration regression test to require no hip-abduction reward; add a numerical comparison of the configured tracking rewards against Go2's exp(-squared_error/0.25).
- [x] Run the relevant tests and observe the missing-profile/old-hip failure.
- [x] Add the named profile, allow it in both launchers, preserve terrain collision setup for the new profile, and disable the hip term.
- [x] Verify the profile tests and focused actual IsaacLab configuration tests. Preserve all unrelated workspace changes.
- [x] Validate the original checkpoint; stop only the verified superseded training process. Save a derived initialization checkpoint without terrain_curriculum_state.
- [x] Create run-specific start, TensorBoard and inference scripts; dry-run their parameters, then start the authorized 1500 iterations.
- [x] Inspect saved env.yaml/agent.yaml and logs for checkpoint loading, rewards, terrain fractions, initial levels, AMP/replay settings, and increasing event scalar steps.
- [x] Open the verified new TensorBoard and prepare its URL, complete inference command, and checkpoint cleanup inventory/instructions for delivery.

## Launch verification

The run started at 2026-10-20 22:47:17 local time; expected final checkpoint remains model_25499.pt. This records a verified launch, not completion of 1500 iterations.

43 focused tests passed. Read-only code review found no concrete correctness issues. The derived checkpoint exactly preserves every original state except terrain_curriculum_state; the original SHA-256 remains unchanged. In the first saved checkpoint, AMP update count increased from 3910 to 3911, all six discriminator tensors changed, and policy and discriminator tensors were finite. The exact run's saved settings and 167 scalar tags were verified, with event steps increasing from 24000 through 24011. TensorBoard port 6046 returned real scalar steps through HTTP. Inference dry-run resolved model_24000.pt inside this new run with one environment, CPU device, mixed terrain and adjustable speed limits. No inference GUI was started.

Evidence is saved under outputs/2026-10-20/from_model24000_terrain85complex_go2tracking_nohip_amp_1500it: launch.json, checkpoint_preparation.json, previous_run_stop.json, verification.json, amp_update_verification.json, tensorboard_verification.json and tests_green.log.
