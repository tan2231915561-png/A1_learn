# Contact-slip and command coverage implementation plan

> **For agentic workers:** Use executing-plans to implement these tasks in the current isolated workspace; use requesting-code-review for an independent review before launch.

**Goal:** Start a 500-update pilot from model 61878 with preserved pure command families and a modest recovery-aware contact-slip penalty.

**Architecture:** Keep the existing categorical sampler and IsaacLab parent feedback; restrict heading eligibility to mixed category 5. Implement a small pure-PyTorch reward module reusing terrain/posture gates, wire it through runtime overrides, and expose a launcher switch.

**Tech Stack:** Python, PyTorch, IsaacLab, RSL-RL, PowerShell.

## Task 1: Backup and heading regression

- [x] Verify branch isolation and clean tracked baseline; archive d8d4deb and copy/hash model61878 in `outputs/backups/contact_slip_from61878_20261025`.
- [x] In `tests/test_heading_velocity_command.py`, use known six-family commands, call actual `_resample_command` / parent `_update_command`, rotate the robot, and assert categories 0..4 stay direct while category 5 follows heading. Include partial IDs, disabled feedback, wrap/clamp and simple-terrain range behavior.
- [x] Run the targeted test with `D:/NVIDIA/env_isaaclab/Scripts/python.exe -m pytest tests/test_heading_velocity_command.py -q`; require failure at overwritten direct yaw / heading eligibility, then restrict eligibility to category 5 in `isaaclab_ext/a1_locomotion/categorical_velocity_command.py` and rerun.

## Task 2: Contact-slip reward

- [x] Add `tests/test_contact_slip.py`: actual tensor cases for stationary feet under translating base; a loaded moving foot; an unloaded moving foot; stale history with zero current load; distinct sensor/asset ID orders; speed deadband; lateral/yaw/stand command gates; complex terrain quarter-scale; reset/push/tilt recovery; fast yaw retaining the penalty. Require a missing-module failure before implementing.
- [x] Implement `gogo_learn/dreamwaq/contact_slip.py` function `contact_foot_slip(env, asset_cfg, sensor_cfg, command_name='base_velocity', contact_threshold=5., speed_deadband=.03, complex_scale=.25, linear_threshold=.05, yaw_threshold=.1)` exactly as the approved spec. Run `python -m pytest tests/test_contact_slip.py tests/test_terrain_posture.py -q`.
- [x] Add actual config tests to `tests/test_heading_velocity_command.py` for opt-in reward callable/weight/parameters, disabled behavior, invalid negative-weight input, unchanged clearance, no hip objectives and recovery push wiring.
- [x] Wire `GOGO_CONTACT_SLIP_WEIGHT` in `_gogo_apply_terrain_and_command_overrides` in `training/isaaclab_train.py`. Require a finite strictly negative value, posture recovery configuration and the existing foot entities. Update `training/start_speed_posture_continuation.ps1` with `-ContactSlip`, default `-ContactSlipWeight=-0.1`, the environment entry and launch metadata. Use the date at launch instead of a hardcoded date.

## Task 3: Validate, review, launch

- [x] Run related heading, contact-slip, posture, airtime, curriculum, zero-offset and motor/config suites. Parse PowerShell syntax and dry-run the exact continuation to verify checkpoint, weights, environment count and budget.
- [x] Independently review the changed files against the spec; resolve important issues before launch. Commit scoped code/tests/docs only.
- [x] Confirm no active trainer, launch 4096 environments / 500 updates from model61878 with `-TerrainPosture -RepairAirtime -DisableHipPenalty -FlatRatio .5 -TerrainPreset Mixed -HeadingControl -MaxYaw 2 -ContactSlip -ContactSlipWeight -.1 -IndependentRewardWeights -TaskWeight .8 -AmpWeight 1`.
- [x] Inspect saved config and runtime logs for resume, curriculum, no terrain collision cooking failures, finite rewards and advancing iterations/checkpoints. Verify restored actor/CENet/AMP optimizer state rather than resetting networks.
- [x] Start TensorBoard on a free local port; verify actual run tags/scalars over HTTP before opening its filtered URL. Create a helper selecting only this exact run and dry-run CPU inference with speed bounds. Record the run path, PID, source hash, code commit and verification in `training/docs/2026-10-25-contact-slip-launch.md`.

No external publication, GUI inference or scheduled monitoring is part of this launch.
