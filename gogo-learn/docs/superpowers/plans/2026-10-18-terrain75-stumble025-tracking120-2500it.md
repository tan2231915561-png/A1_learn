# Terrain 75% Flat Continuation Plan

Execute inline in the existing training worktree. The user requested lower stumble cost, slightly stronger velocity tracking, 75% flat terrain and 2500 iterations from model_24600.

**Goal:** Launch the requested continuation and provide verified TensorBoard and adjustable-speed inference access.

**Architecture:** Add `terrain_stumble025_tracking120` inheriting `terrain_go2_adaptive_24000`. Change only stumble -0.5 to -0.25, linear tracking 1.0 to 1.2, angular tracking 0.5 to 0.6. Keep tracking widths, relaxed collision contract, self collisions, observation/encoder contracts and curriculum rules. Restore the exact model_24600, its PPO/CENet/AMP and curriculum state, use 1024 environments, task/AMP 0.9/0.1 and AMP coefficient 0.5. Set flat proportion 0.75; distribute 0.25 among the existing complex-terrain families.

**Tech Stack:** Python/PyTorch, PowerShell, IsaacLab, DreamWaQ/PPO/AMP, TensorBoard.

- [x] Register the separate profile and allow it in both launchers; preserve its parent's collision handling.
- [x] Run existing reward-profile, launcher and terrain-contract tests (25 passed). Dry-run the exact checkpoint and compare the profile to its parent. This is a configuration change; add no tests that merely repeat constants.
- [x] Launch 2500 additional iterations. Verify effective env.yaml, restored checkpoint/state and advancing iterations.
- [x] Save launch metadata, training command and latest-model inference script. Verify TensorBoard scalars for this exact run, open its filtered URL and prepare a complete absolute-path inference command.

## Launch verification

- Actual run: `2026-10-18_16-33-11_from_model24600_terrain75flat_stumble025_tracking120_task09_amp01_continue2500it_20261018`.
- Training PID 44156; logs confirm iterations 24600/27100 onwards. Expected final file is model_27099.pt under the runner's existing numbering convention.
- Effective configuration confirmed all requested weights and terrain proportions, self collisions enabled, current-frame-only thigh contact penalty, no expert-state initialization, and the existing curriculum function.
- First saved checkpoint confirms PPO and CENet optimizer counters 12020 -> 12040 and AMP update count 4511 -> 4512; observation contracts are preserved.
- TensorBoard runs separately on localhost:6032, session 47878. Its scalar API exposes 165 tags, including per-terrain levels, and showed data through step 24653 during the first verification.
- Adjustable-speed inference script dry-run succeeded from D:\A1_DreamWaq\My_unitree_go2_gym. It selects the latest numeric checkpoint inside this exact experiment each time it is launched.
- Reproducible commands and evidence are saved under `outputs/2026-10-18/from_model24600_terrain75flat_stumble025_tracking120_task09_amp01_continue2500it_20261018/`.

Training completion and improved stair performance require subsequent observation; neither is established by a successful launch.
