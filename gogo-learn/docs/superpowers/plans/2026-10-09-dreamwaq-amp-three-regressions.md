# DreamWaQ AMP Three Regression Fixes

> Execute the user-approved fixes in place, preserving existing unrelated changes. Use test-driven-development and requesting-code-review.

**Goal:** Correct automatic RSI actuator timing, anatomical std bounds and disabled CENet velocity sampling.

**Architecture:** Keep the existing DreamWaQ model and checkpoint tensor shapes. Remove the reset-local whole-scene actuator flush, initialize expert joint targets directly, and retain kinematics refresh. Map existing hip/thigh/calf std coefficients by resolved action joint names and enforce bounds through a PPO post-step hook. Bypass velocity reparameterization when disabled while preserving VAE context sampling.

**Tech Stack:** Python, PyTorch, RSL-RL 3.0.1, IsaacLab, fitted PACE motor.

## Scope

Preserve reward weights, data, command sampling, height target 0.314, motor gains and physical delay parameters. Do not start a new training run or reset saved optimizer state. Explicit env.reset() retains the upstream IsaacLab initialization flush; the production fix targets the extra flush in automatic episode resets.

## Tasks

- [x] Add behavioral regressions in tests/test_dreamwaq_amp_training_regressions.py and tests/test_amp_expert_reset_application.py. Verify reset leaves non-reset motor history unchanged, expert targets match restored joint states, joint coefficients follow reordered action names, projection runs between optimizer steps, and disabled velocity sampling remains differentiable without noise.
- [x] Run the new CPU tests before edits and confirm each failure reproduces its specified defect.
- [x] Update isaaclab_ext/a1_locomotion/envs.py: remove reset-local scene.write_data_to_sim(); set expert position targets to jp and velocity/effort targets to zero for env_subset only.
- [x] Update gogo_learn/dreamwaq/rsl_rl.py and amp_rsl_rl.py: add a post-optimizer projection hook; map 0.05 hip, 0.02 thigh, 0.05 calf by action joint names and matching limits. Support scalar/log std without changing the chosen coefficients. Cache static per-joint floors outside repeated minibatch work.
- [x] Update gogo_learn/dreamwaq/model.py: use velocity_mu directly when sample_velocity=False. Preserve the sample_velocity=True and stochastic context paths.
- [x] Run focused CPU regressions and existing DreamWaQ/AMP tests. Update the existing synthetic robot fixture to expose resolved action joints.
- [x] Run a small real flat-environment reset and PPO/AMP update smoke check, using a temporary test runner and saving its results under outputs/2026-10-09. Confirm expert state application, unchanged non-reset delay history, finite updates, and loading model_22096 without tensor changes.
- [x] Obtain an independent review of the scoped diff, address material findings, and record verification. Keep production training stopped.
