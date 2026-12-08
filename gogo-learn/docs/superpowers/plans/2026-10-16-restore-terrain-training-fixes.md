# Restore terrain training fixes implementation plan

> **For agentic workers:** Execute the user-approved restoration in the existing training worktree. Request an independent code review before the replacement long run.

**Goal:** Restart from original model_20097 with the previously validated terrain fixes, 261D critic, sampled training encoding, and task/AMP weights 0.9/0.1.

**Architecture:** Inherit the privileged training/play environments from the Go2-zero-offset terrain recovery tasks. Preserve the current training task's past-only/clean-target CENet contract while restoring structural checkpoint information; inference continues to restore the source checkpoint's exact timing. Explicitly select the calibrated clearance-enabled reward profile in the launcher.

**Tech Stack:** Python, PyTorch, IsaacLab, pytest, PowerShell, TensorBoard.

## Approved configuration

- Physical self-collision enabled; foot-clearance weight -0.5.
- Six source frames: CENet consumes the preceding five and reconstructs clean current 45D observations.
- TerrainTraversalCommand holds rough-terrain commands for the episode; flat resampling remains 5–10 seconds.
- Restore traversal curriculum, curriculum rough terrain, reported PACE torque, zero-offset randomization ±0.035, and non-foot contact counting.
- Retain latest L1 height cost -5, command expansion, 20% flat terrain, 261D critic, sampled 3D velocity/16D context training codes, and no expert-state initialization on rough terrain.
- Preserve actor/AMP checkpoint state; reset PPO/CENet optimizers for shape migration. Train 20,000 additional iterations with 1,024 environments from original 20097.

## Tasks

- [x] Stop only the superseded training process and retain its artifacts.
- [x] Add failing regressions for corrected environment inheritance, training versus inference timing, launcher reward profile, and inherited motor runtime validation.
- [x] Fix inheritance, checkpoint history restoration control, explicit launcher profile, and motor guard; keep deterministic inference.
- [x] Run focused CPU/config tests and an actual simulator rollout/PPO update with original 20097's migrated weights.
- [x] Obtain independent code review and resolve material findings.
- [x] Launch the corrected long run, verify effective dumped configuration, TensorBoard events, finite losses and critic updates.
- [x] Supply a filtered TensorBoard URL and executable latest-checkpoint inference script using the matching self-collision/zero-offset play environment.

## Completed validation

- Regression suite: 94 tests and 7 subtests passed. Review's stage-mismatch regression was reproduced in both directions, fixed, and passed in the subsequent 20-test/2-subtest focused suite.
- Actual sampled model_20097 simulator smoke passed: live self-collision, active clearance, clean 270D source/45D target, 261D critic, rough command hold, finite losses and updated appended critic columns.
- Independent review's only P2 (wrong-stage migration silently overriding encoding mode) was fixed and re-reviewed with no remaining launch blockers.
- Corrected run: `2026-10-16_02-05-21_from_model20097_terrain_fixes_critic261_sampled_task09_amp01_continue20000it_20261016`.
- Dumped effective configuration and live TensorBoard verified; model_20100 records corrected history and sampling. Critic's new 26 columns changed, PPO optimizer reached step 80, and model tensors are finite.
- Handoff and reproducible verification: `outputs/2026-10-16/from_model20097_terrain_fixes_critic261_sampled/`. Inference dry run selects the latest numeric checkpoint within this exact run and explicitly uses Privileged-Play.

## Verification commands

Use D:/NVIDIA/env_isaaclab/Scripts/python.exe with the existing bundled RSL-RL runtime on PYTHONPATH. Run pytest on test_privileged_checkpoint_migration.py and test_dreamwaq_checkpoint_history.py for CPU checks, test_privileged_critic_cfg.py/test_go2_zero_offset_trial_cfg.py for simulator-backed config checks, and test_privileged_runtime.py for the small real rollout/update. Inspect actual new params/env.yaml and params/agent.yaml before declaring launch successful. Compare a newly saved model against migrated 20097 to establish critic and appended-column updates.
