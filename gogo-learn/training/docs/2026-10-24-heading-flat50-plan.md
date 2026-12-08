# Heading / flat50 continuation plan

User-authorized run: resume the original model60880 from the 15:46:41 task08/amp07 run;
4096 environments, 500 additional updates, independent task=0.8 and AMP=0.7.
Use the full mixed terrain set with flat=0.50 and each nonflat share multiplied
by 0.50/0.70 relative to the source. Preserve geometry, variable stair splits,
airtime repair, no hip penalties, posture recovery gates, motor and observations.

Implement Go2 heading conversion in the existing categorical command generator:
uniform absolute target heading [-pi, pi], gain 0.5, all non-standing commands
use heading; standing remains zero. Keep linear command category coverage and
terrain-specific x ranges. Refresh at 10 seconds as in Go2. Set yaw limits and
curriculum bounds to [-2, 2]; the gain bounds generated heading rates to pi/2.
Preserve the requested yaw range across resume while restoring linear ranges
and other optimizer/curriculum state. With 1024 ->4096 environments, terrain
levels are resampled around the source mean; family assignments use the new mix.

- [x] Read Go2 sampling, A1 command generator, curriculum restore and saved config.
- [x] Back up tracked code and original model60880 with SHA256 before editing.
- [x] Add behavioral tests for actual heading resample/update, partial IDs,
      disabled mode, standing, wrap/clamp, runtime config and resume yaw range.
- [x] Observe the missing-feature failures, then implement minimal opt-in changes
      in categorical_velocity_command.py, velocity_command_curriculum.py,
      training/isaaclab_train.py and start_speed_posture_continuation.ps1.
- [x] Run related tests, inspect diff and independently review before launch.
- [x] Launch only after verifying no active trainer. Verify collision mesh cooking,
      actual heading activity and feedback, weighted rewards, finite checkpoint,
      restored optimizers and completed episodes; publish TB link and inference command.

Tests: actual IsaacLab UniformVelocityCommand parent under tests.pace_test_app;
pytest heading, runtime controls, velocity curriculum, simple terrain, motor/config,
airtime and posture suites with the bundled IsaacLab Python and pinned RSL runtime.
No GUI inference is started for this training request. Keep the existing worktree.
