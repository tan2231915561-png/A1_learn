# GO2 zero-offset trial implementation

1. [complete] Add failing behavioral tests for replacing fitted bias with independent
   uniform offsets and updating only selected environments.
2. [complete] Implement a startup event in go2_motor_zero_offset.py; add isolated terrain
   recovery train/play configs and register both tasks. Existing configs stay
   unchanged. Enable the existing body-frame foot-clearance term in both configs.
3. [complete] Extend the calibrated launcher to accept the new task, and the existing WASD
   launcher to accept an optional task. Add a dedicated trial launcher with
   model_44000 / 500-iteration defaults and preserve flags.
4. [complete] Run targeted tests and a real simulator smoke check of PD sign, reset
   persistence, checkpoint loading and finite observations/rewards.
5. [complete] Review changes, launch the 1024-environment trial, verify live iterations and
   TensorBoard scalars, open its filtered URL, and provide the executable single
   robot WASD command using the new nominal play task.

The first entrypoint launch stopped before PPO updates because its motor runtime
guard recognized ReportedPaceDCMotor only for the original Recovery task. Added
the two exact new task IDs and additional checks for zero fitted bias, finite
runtime offsets within the GO2 range, and nominal play offsets equal to zero.
The reproducing guard test failed before the change and now passes. All 26
simulator/config regression tests and 12 pure event/profile tests pass.
