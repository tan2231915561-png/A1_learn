# DreamWaQ Normalization A/B Results

Date: 2026-08-26

## Controlled Setup

```text
robot/task: A1 PACE DreamWaQ FlatStart
motor: official PaceDCMotor, fitted internal delay
seed: 42
training: random initialization, 128 environments, 50 iterations
evaluation: deterministic, 64 environments, 600 steps, vx command 0.35 m/s
```

The two arms differed only in observation/target preprocessing:

```text
OnlineRMS: shared 45D history RMS + 235D critic RMS + 3D true-velocity RMS
FixedScale: ang_vel 0.25, command (2,2,0.25), joint_vel 0.05, base velocity 2.0; RMS off
```

## Results

| Metric | OnlineRMS | FixedScale |
|---|---:|---:|
| Final training base-contact metric | 0.5234 | 0.9297 |
| Evaluation mean vx | 0.0003 m/s | -0.0022 m/s |
| Evaluation environments terminated | 0/64 | 0/64 |
| Evaluation torque absolute mean | 2.4060 Nm | 2.1626 Nm |
| Evaluation torque absolute max | 18.2224 Nm | 18.4302 Nm |
| Joint-limit violation fraction | 0 | 0 |

Both candidates learned a stable standing policy rather than commanded walking. OnlineRMS tolerated stochastic exploration better, but neither passed the walking gate. No 500-iteration production run was started.

## Review Fixes

Review found that the first OnlineRMS implementation could train and evaluate inside Python but could not be exported: Isaac Lab's generic exporter applied a 45D normalizer directly to a 225D history. Commit `de06487` embeds the frame-wise normalizer inside the DreamWaQ inference actor after term-major history reordering and leaves the generic exporter normalizer as Identity.

The TorchScript round-trip test now requires exported actions to match `act_inference`. The privileged-velocity evaluator also obtains velocity through `get_critic_velocity_target`, preserving the OnlineRMS/FixedScale coordinate system.

## Artifact Status

The seed-42 50-iteration models predate the embedded-normalizer checkpoint layout. They are comparison evidence only and must not be resumed.

The post-fix smoke artifact is:

```text
logs/rsl_rl/gogo_a1_pace_dreamwaq_flat_start_online_rms_v0/
2026-08-26_12-09-22_from_scratch_online_rms_seed43_16e_2it/model_1.pt
SHA-256: fe8fa4ad21b829a8d98d9ce06aa2e826e6212e44c71bc80da2ff9a7be84c1dc4
```

It proves random-init training and the new checkpoint layout, not walking quality.

## Decision

OnlineRMS is the surviving preprocessing candidate for the next experiment because it had substantially fewer stochastic base-contact terminations. The next experiment must change the walking acquisition setup and repeat from random initialization. It must not claim success until deterministic vx tracking is materially above zero.
