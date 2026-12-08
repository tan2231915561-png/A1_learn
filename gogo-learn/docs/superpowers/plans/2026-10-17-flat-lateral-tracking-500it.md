# Flat Lateral Tracking Implementation Plan

> Execute inline. The user confirmed stable heading with persistent lateral slip and approved continuing model_21095 for 500 iterations.

**Goal:** Increase sensitivity to lateral velocity error while preserving commanded lateral motion and the current forward tracking kernel.

**Architecture:** Add a body-frame anisotropic XY exponential reward, selected only by a new `flat_stability_lateral_tracking` profile. Keep the existing reward tag and weight, use std 0.20 for X and 0.15 for Y, and retain lateral residual weight -1.5. Actor/critic observations and checkpoint structure stay compatible.

**Tech Stack:** Python/PyTorch, PowerShell, IsaacLab, DreamWaQ/PPO/AMP, TensorBoard.

## Implementation and verification

- [x] Add numerical tests that exact nonzero lateral commands earn full reward, equal Y errors cost more than X errors, changing Y std leaves pure X errors unchanged, and invalid widths fail clearly. Run them before implementation and confirm missing-function failures.
- [x] Implement `track_lin_vel_xy_exp_anisotropic` in `isaaclab_ext/a1_locomotion/mdp.py`. Add the independent profile and std_y propagation in `gogo_learn/dreamwaq/amp_reward_config.py`; bind the new function only when std_y is configured in the flat environment. Allow the profile in `training/start_amp_flat_calibrated_short_run.ps1`.
- [x] Run numerical tests and existing reward/launcher tests. Dry-run a 500-iteration continuation from the exact model_21095 checkpoint with 1024 environments, task 0.9, AMP 0.1, preserved optimizer and AMP state. Result: 21 passed and 8 subtests passed.
- [x] Launch training, verify env.yaml resolves the custom function and std values, and create this run's handoff, inference script and completion recorder. Start TensorBoard on port 6028, verify scalar data and open the filtered run URL in Codex. Run started 2026-10-17_13-54-52; verified 75 scalar tags and samples through iteration 21102. Inference dry-run selects this run's model_21100.pt. Codex browser open was requested.
- [x] Provide the TensorBoard URL and a full absolute PowerShell inference command with configurable speed bounds. Compare physical lateral residual estimates using each run's actual penalty weight; do not interpret raw exponential tracking rewards as directly comparable after the kernel changes. The background completion recorder will set the handoff's completion status and final checkpoint after training exits; results are pending.

## Approved reward

For body-frame errors ex = vx - command_x and ey = vy - command_y:

`reward = exp(-(ex / 0.20)^2 - (ey / 0.15)^2)`

Only the Y denominator changes relative to the preceding trial. With nonzero commanded Y and accurate tracking, both errors are zero and reward remains 1.
