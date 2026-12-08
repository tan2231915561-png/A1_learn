# AMP Flat Calibration Short Run Implementation Plan

**Goal:** Fix flat AMP disturbance/reset behavior and run 500 iterations from model_19598 with calibrated task/AMP rewards and 1024-env sampling ratios.

**Architecture:** Restrict the disturbance change to the flat continuation task. Keep existing style pools for RSI, use all valid expert frames as fallback for absent categories, and count only successful writes. Use a separate reward profile and launcher to avoid changing historical presets. Preserve DreamWaQ architecture, PACE dynamics, full command ranges, global discriminator sampling, PPO/CENet Adam state, and adaptive learning rate.

**Tech Stack:** Python/PyTorch, pytest, IsaacLab, PowerShell, RSL-RL 3.0.1, TensorBoard.

## Design

- Disable reset-mode permanent trunk wrench for the flat continuation task. Retain the existing interval velocity push every 6-10 seconds.
- Draw expert-reset candidates with probability 0.85. Missing style pools fall back to the same dataset's valid global frames. Raise on missing commands or an empty fallback; never silently drop selected candidates. Increment success counters after all root/joint writes; log cumulative applied/generic/fallback counts and applied fraction.
- Apply the existing physical expert-frame filter to RSI as well as discriminator data.
- New reward profile: linear tracking 1.0, yaw tracking 0.5, std 0.5, existing posture/energy/limit/contact terms retained, foot clearance off. Height target stays 0.314 and error stays squared. Height weight -100 equates the GO2 -5 L1 penalty at a 0.05 m error; this is a calibration point, not a globally identical function.
- Reward mode is GO2 additive with coef=0.5 (task + 0.01*f(D)); proceeded with the stated default after no optional preference arrived before launch.
- AMP batch = envs*24/4, therefore 6144 at 1024 envs; replay = 1000000*envs/4096, therefore 250000. Keep epochs=5, minibatches=4, dt=0.02, physical expert filtering on.
- Restore model_19598 policy and PPO/CENet optimizer. Rebuild the AMP discriminator, pure-variance normalizer, AMP optimizer moments and replay because old AMP normalization is invalid. Do not reset the PPO/CENet optimizer or change its inherited LR solely for this experiment.
- Run 500 iterations headless on a plane, seed 42, checkpoints every 100, TensorBoard under the existing experiment root. Do not automatically extend beyond 500.

## Tasks

- [x] Add regression tests executing the actual RSI method with absent pools and failed writes; add a flat config assertion for no permanent wrench and retained interval push; add calibrated reward-profile checks.
- [x] Run the new tests and confirm the intended failures.
- [x] Fix RSI fallback/counters/filtering, expose actual reset metrics, and disable permanent wrench only on the flat task.
- [x] Add the calibrated reward profile and a dedicated launcher that derives batch/replay from environment count; record checkpoint and experiment settings.
- [x] Run targeted AMP/PPO checkpoint, normalizer, reset, reward and environment tests; review changes without reverting existing work. Targeted suite: 61 passed.
- [x] Launch the short run and verify saved env/agent settings, applied expert-reset ratio, preserved policy/PPO/CENet states, fresh AMP state, and TensorBoard visibility. Run: 2026-10-09_13-21-46_from_model19598_flat_calibrated_additive_rsi85_push_500it_20261009. Initial weights/moments match exactly; AMP update count/replay/moments are empty; reset fraction reached 0.8507 by iteration 19696. Independent scoped review: no actionable findings.
- [x] Monitor to completion or a diagnosed failure. Finished all 500 iterations through step 20097 at 2026-10-09 13:40:32. No training process remains, stderr empty, final checkpoint has no nonfinite tensors. Stable-window comparison and limitations are recorded in outputs/2026-10-09/amp_flat_calibrated_short_run.md. No automatic extension.

## Acceptance

Every sampled RSI candidate receives valid expert state even when its label pool is absent. Success is never counted before all writes return. The observed applied fraction converges statistically to 85%, with fallback use visible. Training's active event table contains interval push and no reset trunk wrench. New AMP batch/replay settings match the 1024-env ratio. Checkpoints and event files advance; any error is reported from the actual logs. Completing a short run does not by itself prove gait convergence.
