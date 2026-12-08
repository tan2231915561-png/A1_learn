# Flat Angular and Lateral Penalties Implementation Plan

> Execute inline in the existing training worktree. The user approved increasing the two proposed penalties and training for 500 iterations.

**Goal:** Continue the exact model_21594 checkpoint on flat ground with roll/pitch angular-velocity weight -0.40 and lateral command-residual weight -3.0.

**Architecture:** Add the independent `flat_stability_angular_lateral` profile by inheriting `flat_stability_lateral_tracking` and overriding only these two weights. Register it with the existing PowerShell launcher. Preserve X/Y tracking widths 0.20/0.15, posture weight -1.8, clearance weight -0.75, yaw-hold weight -0.25, task/AMP weights 0.9/0.1, observations and checkpoint structure. Resume PPO/CENet optimizers and AMP discriminator/normalizer state, with replay refilled normally.

**Tech Stack:** Python/PyTorch, PowerShell, IsaacLab, DreamWaQ/PPO/AMP, TensorBoard.

## Implementation and verification

- [x] Add `AMP_FLAT_STABILITY_ANGULAR_LATERAL_REWARDS` with `ang_vel_xy_l2.weight = -0.40` and `lateral_vel_penalty.weight = -3.0`; register the profile in `gogo_learn/dreamwaq/amp_reward_config.py` and allow it in `training/start_amp_flat_calibrated_short_run.ps1`.
- [x] Run existing reward-profile, launcher and anisotropic tracking tests. Inspect the resolved profile against its parent and dry-run the real checkpoint with 500 iterations, 1024 environments, lerp/task weight 0.9 and preserved AMP. No new constant-mirroring tests are needed for this configuration-only change. Result: 21 tests and 8 subtests passed; the resolved profile differs from its parent only in the two approved weights, and the exact checkpoint dry-run preserves optimizer/AMP state.
- [x] Launch training from the exact completed model_21594. Verify the saved env.yaml weights, anisotropic function and command ranges, checkpoint restoration, and advancing TensorBoard scalars. Save launch/handoff files, an absolute-path-compatible `infer_latest.ps1`, and the completion recorder under this experiment's output directory. Run: `2026-10-17_15-43-57_from_model21594_flat_ang040_lateral300_task09_amp01_continue500it_20261017`; training PID 60532. The effective RewardManager and env.yaml contain -0.4/-3.0; PPO/CENet optimizer step counters advance from 30000 to 30140 in model_21600.
- [x] Start TensorBoard on an unused port with this exact run name, confirm event scalars are served, open its filtered URL in Codex, and validate the inference command using `-DryRun` after the first checkpoint exists. Port 6029 serves 79 scalar tags; HTTP samples advance through iteration 21620. The browser-open request was queued by Codex. The full inference command was dry-run from the user's separate project directory and selects this run's model_21600 with the requested speed bounds.
- [x] Prepare the training status, filtered TensorBoard URL, and full executable inference command with adjustable MaxX/MaxY/MaxYaw for the response. Retain the preceding run as the comparison baseline; changed reward magnitudes alone do not establish physical improvement. The 500-iteration job is running; the completion recorder will update handoff.json and select model_22093 after successful completion.

## Comparison baseline and evaluation

The previous run's last 100 iterations (21495-21594) have rollout lateral-error RMS 0.04276543 m/s, angular-velocity episode cost -0.03003109 at weight -0.25, and lateral-residual episode cost -0.00285335 at weight -1.5. Compare unweighted physical metrics; divide episode costs by the actual effective weights before comparing squared errors. A deterministic before/after play assessment should use identical straight commands with Y=0 and yaw=0, and report lateral bias/displacement together with roll/pitch angular velocities. Training launch does not establish that these behaviors have improved.
