# Sustained Base Contact Continuation Implementation Plan

> Execute inline in the existing linked worktree; the user has authorized implementation and an additional 1500 iterations.

**Goal:** Resume model_49496 with XY weight 2.48832 and terminate only after trunk contact exceeds one second.

**Architecture:** Reuse the existing sensor's per-body contact timer in a stateless termination function. Opt in through the AMP continuation configuration. Restore all learning and curriculum states into a separate run.

**Tech Stack:** PyTorch, IsaacLab, unittest, PowerShell, TensorBoard.

- [x] Write failing behavioral tests in tests/test_sustained_base_contact.py. Test current contact durations [0,0.2,1.0,1.002] produce [false,false,false,true], trunk selection, interruption/reset, independent environments, invalid duration and mismatched sensor threshold.
- [x] Run `D:\NVIDIA\env_isaaclab\Scripts\python.exe -m unittest tests.test_sustained_base_contact -v` and confirm the missing implementation is caught.
- [x] Create gogo_learn/dreamwaq/contact_termination.py with `sustained_base_contact(env, threshold, duration_s, sensor_cfg)`. Validate finite nonnegative duration, enabled timer, matching force threshold; return any selected body's current_contact_time > duration_s.
- [x] Add an opt-in GOGO_AMP_BASE_CONTACT_DURATION_S hook in isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py. Preserve the existing trunk selector and threshold.
- [x] Pass focused tests, then a real ContactSensor/TerminationManager smoke test validating time accumulation, detachment and reset.
- [x] Verify the source training exited normally, events ended at49496 and model_49496 policy/AMP are finite; write completion verification for the source experiment.
- [x] Create the new experiment's start_training.ps1, infer_latest.ps1, start_tensorboard.ps1 and experiment.json. Preserve the established runtime and replay settings, use 1500 updates, expected final50995, and XY weight2.48832/std0.3.
- [x] Dry-run launch and inference, inspect PowerShell parsing, then launch once without another trainer running.
- [x] Verify saved env.yaml/agent.yaml differ only in authorized reward/termination values and run metadata; confirm optimizer/AMP and curricula restoration, numerical finiteness and growing scalar steps.
- [x] Start the run's TensorBoard on6056, verify HTTP scalar tags/steps, open it in Codex, and deliver its link and complete latest-model inference command.
