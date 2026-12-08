# GO2 motor zero-offset continuation trial

Approved scope: resume model_44000 for 500 iterations with network and optimizer
states preserved. Replace fitted PACE encoder bias with the GO2 motor zero-offset
distribution and enable the GO2 foot-clearance term. Keep DreamWaQ, terrain
recovery, command ranges, task/AMP mix, other rewards and other randomizations.

Use separate train and play task registrations so existing tasks retain their
fitted PACE bias. Train samples independent per-environment, per-joint offsets
uniformly from [-0.035, 0.035] radians at startup, then holds them across resets.
This matches the reference fork's _process_dof_props(), not per-step noise.
Overwrite zero-centered offsets; never add them to fitted encoder bias.
Apply them once inside the existing PACE PD position error. Keep its gains,
effort/speed limits, armature and torque delay. Nominal play uses zero offsets.

Foot clearance uses the existing body-frame implementation, target -0.20 m and
weight -0.5: sum((foot_z_body + 0.20)^2 * norm(foot_velocity_body_xy)). It is not
an absolute ground clearance target or a hip-width constraint.

Keep task/AMP = 0.9/0.1, AMP coefficient 0.5, dt 0.02, 1024 environments,
24 steps, 5 epochs, 4 mini-batches, AMP batch 6144, replay capacity 250000,
checkpoint every 100 iterations, physical expert-frame filtering and global
expert sampling. PPO/CENet optimizer, AMP discriminator, normalizer and Adam
state load from the source. Replay refills because checkpoints do not serialize
its transitions. Existing CENet reconstruction losses are unchanged.

Validate range/centering/subset behavior, both task configs, actual PD sign,
startup/reset persistence, source model and optimizer restoration, active reward
terms, finite rollout and TensorBoard event visibility before reporting launch.
This bundled two-change experiment tests practical improvement and does not
separately establish which change caused it.
