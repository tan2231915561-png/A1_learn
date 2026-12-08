# Terrain Recovery Implementation Plan

**Goal:** Correct verified training defects and run a 500-iteration terrain trial from model_25900 with preserved network/optimizer state.

**Approved design:** The user's preceding approval covers implementation and trial. Keep task/AMP=0.9/0.1, 1024 environments, 100-iteration checkpoints, target height0.314, foot-clearance disabled, current actor/CENet/critic normalization and architecture. Critic-noise, height-definition and CENet-objective ablations remain separate future experiments. No additional approval gate is needed.

**Architecture:** Local PACE subclass fixes reported torque without changing fitted dynamics. A terrain experiment subclass keeps previous tasks reproducible. New curriculum roughness scales signed amplitude from0.01 to0.05m with coarse0.2m linear interpolation. Stable rough-terrain traversal commands and explicit eligible episode progress drive promotion/demotion. Per-terrain diagnostics distinguish motion practice from traversal failure.

**Tech stack:** Python, PyTorch, SciPy, IsaacLab, PowerShell, existing RSL-RL.

- [x] Write focused failing tests for delayed torque reporting and reset behavior; add local actuator adapter and configure only the new experiment to use it.
- [x] Write failing geometry tests for difficulty scaling, bounded interpolation and reproducibility; implement a dedicated terrain generator/config.
- [x] Write curriculum/collision tests for final-command independence, safe stalls, excluded stand/turn episodes, no prior-episode contamination and separate body-contact counts.
- [x] Add terrain trial task/config: contact history10, explicit body-contact penalty, new roughness, stable traversal commands, unchanged other observation/reward contracts.
- [x] Add per-terrain metrics: assigned levels, promotion/demotion, eligible traversal success/stall/fall, episode XY/yaw mean error and collision frequency. Use reset-time logging without per-step CPU synchronizations.
- [x] Verify exact checkpoint load, finite outputs and terrain/RSI contracts with an actual short headless simulator check. Perform fixed-command deterministic baseline/new evaluation where feasible.
- [x] Review changes, run relevant CPU regressions, and resolve actual integration failures before launching. Reviewer identified stale diagnostic reports; reset batching and retained extras are both covered by regressions. 133 tests and26subtests pass.
- [x] Launch500 iterations from model_25900 preserving PPO/CENet/AMP states; replay refills because checkpoint does not store samples. Keep existing terrain levels on resume and record terrain generation contract in the run config. Initial19:08run was stopped after validation to correct diagnostic reuse; replacement resumes the same25900 baseline.
- [x] Confirm iterations advance, checkpoint saving and TensorBoard scalars appear; open filtered TensorBoard and provide complete one-dog WASD inference command. Validated replacement through25957, finite saved state, restored optimizer steps, full timeout/reset/progress lifecycle, and sparse per-terrain episode reports without duplicate no-reset records.

Production changes are restricted to this trial's integration and narrowly scoped shared fixes. Existing unrelated worktree edits are preserved. User did not request a repository commit in this turn.
