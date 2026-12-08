# A1 terrain continuation with flat gait checks

**Goal:** Start from the approved original model_24000.pt, train 1000 iterations at 85% flat, then increase complex terrain only while flat locomotion remains acceptable. Never reduce flat below 70%.

**Architecture:** Reuse the existing AMP terrain training launcher and evaluation tool. Keep the current terrain_stumble025_tracking120 reward profile, task/AMP=0.9/0.1, AMP coefficient=0.5, 1024 environments, seed 42, and all checkpoint learning state. Keep expert-state initialization disabled. A thread heartbeat checks completion and runs evaluation between stages; it never changes terrain while a trainer is running.

## Authorized stages

- 85% flat for 1000 iterations from original model_24000.pt.
- If the flat check passes, 80% flat for 1000 iterations from the accepted checkpoint.
- If it passes, 75% flat for 1000 iterations.
- If it passes, 70% flat for 1000 iterations, then stop the staged experiment.
- Any failed, incomplete, or nonfinite evaluation prevents the next stage. Preserve the most recent accepted checkpoint and report regression. Do not automatically extend a failed stage or alter rewards/network/AMP mixing.

## Flat gait check

Use original 24000 as the fixed reference throughout, rather than allowing incremental regressions against the preceding stage. Use the same evaluation task (real plane), seed, nominal dynamics, deterministic policy, 16 environments, 800 steps, and 150 warmup steps for each checkpoint. Commands: zero, x=0.3, 0.8, 1.2, -0.3 m/s, y=0.2 m/s, yaw=0.5 rad/s. Heading conversion stays off.

For each command, require finite complete summaries and no increased fraction of environments that terminate. Compare steady-state roll/pitch absolute means and angular-rate RMS, lateral/yaw residual RMS, forward tracking error, body height, support width, foot duty factors, contact-pair agreement, and per-foot touchdown cadence. Allow at most reference*1.20 plus numerical tolerances (0.01 rad for body angle, 0.03 rad/s for roll/pitch rate, 0.02 m/s for lateral drift, 0.02 rad/s for yaw drift, 0.03 m/s for speed error). Require stance widths not to shrink by over 15% or 1 cm, height change <=2 cm, contact duty and pair agreement changes <=0.10, and moving-foot cadence changes <=20% or 0.15 Hz. Both reference and candidate require >=90% of the planned post-warmup samples. Initial intervals after reset do not enter the steady-state gait check.

These are operational regression criteria, not a proof of visually identical gait. Provide a manual inference script for every stage so the user can override a pass based on observed gait. Respect any new user pause or rejection immediately.

## Execution checklist

- [x] Prepare a copied checkpoint with only incompatible terrain curriculum state removed; verify model, optimizers, AMP, normalizers and command curriculum unchanged.
- [x] Launch stage85, verify saved effective configuration, real iterations, and event scalars.
- [x] Provide and open TensorBoard after data is visible, plus a working inference command with adjustable command limits.
- [x] Extend the existing evaluator only to restore checkpoint observation/critic metadata and report contact-based gait metrics; run meaningful synthetic gait tests and a real simulation smoke test.
- [x] Save reference 24000 flat summaries and stage regression reports. Run expensive evaluation only between training stages.
- [x] Schedule the authorized staged follow-up in this thread. Keep quiet while training state is unchanged; report stage completion, a regression, failure, or required user intervention.

## Terrain state and discretization

The source uses a different terrain grid. Do not restore its global mean difficulty onto the new complex terrains. Initialize terrain levels 0..3 when changing composition and retain all learned network/optimizer state. Use 200 columns in this staged experiment so all six complex terrain families exist even at 85% flat; record requested proportions and actual column counts separately.

## Files

Artifacts and stage state: outputs/2026-10-19/from_model24000_terrain85to70_flat_gait_guard/.
Existing launchers: training/start_amp_terrain_curriculum_long_run.ps1 and training/start_dreamwaq_flat_wasd.ps1.
Evaluation: training/evaluate_dreamwaq_locomotion.py and gogo_learn/dreamwaq/evaluation_metrics.py.


Initial live verification: iteration 24040 (41/1000) reached; TensorBoard Loss/cenet advanced 24032 -> 24034. Baseline stop case is complete; remaining reference cases and stage85 comparisons will run after stage85 releases the GPU. Heartbeat automation a1 checks every 30 minutes.

Stage85 completion (2026-10-19): training exited normally after 1000 iterations and saved model_24999.pt. All seven reference and candidate evaluations completed with finite results and 10400 steady-state samples per command. The gait gate failed 33 of 192 checks, including increased pitch angular-rate RMS at x=0.8, increased roll at x=1.2, and changed support/contact patterns. experiment.json is gait_regression; accepted_checkpoint remains the original unchanged 24000. Stage80 was not launched. Automation a1 was paused and the inference dry run resolved model_24999.pt correctly. Detailed results are in stage85/gate.json, comparison_summary.json, and report.md.
