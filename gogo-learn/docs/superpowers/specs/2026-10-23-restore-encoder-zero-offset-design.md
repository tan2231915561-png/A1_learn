# Restore approved encoder zero-offset randomization

The user identified a regression against the approved October 11 contract. The current variable-tread continuation has no motor_zero_offset event and uses fixed fitted encoder offsets. The inspected continuation chain already lacks the event at the model25499 terrain85 experiment; the exact first historical transition has not been established.

Restore the original contract only: set configured encoder bias to zero, independently sample each environment/joint uniformly in [-0.035,0.035] radians once at startup, overwrite rather than add to the fitted bias, retain across resets and apply through the existing PaceDCMotor PD error. Play uses nominal zero biases. Keep current motor class, fitted friction/armature/delay, all rewards, 25/75 terrain mix and variable treads, AMP task/style .8/.2, optimizer and curriculum states unchanged.

Use isolated train/play registrations so saved historical tasks remain reproducible. Extend the runtime guard by the explicit contract marker, not a hardcoded current task name. Require actual sampled tensor bounds, mean, standard deviation and independence evidence. Record this startup evidence once to the run log; verify config, checkpoint and live events after restarting.

Prepare and test first, then stop only the exact current RunName process tree after preserving its latest checkpoint and reports. Count this run's saved updates inclusively from 57988. Resume the latest saved numeric checkpoint for 1500 minus already accepted updates, accounting for repeated labels. Do not add a fresh 1500 updates. No scheduling, GUI inference, model deletion or automatic reward changes.
