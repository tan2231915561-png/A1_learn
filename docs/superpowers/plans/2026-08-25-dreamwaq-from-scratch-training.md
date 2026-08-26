# DreamWaQ From-Scratch Training Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a new A1 policy from random initialization using the open DreamWaQ CENet/PPO structure, official PACE motor, and a staged Legged-Gym-style terrain curriculum without loading `model_998.pt`.

**Architecture:** Use the existing DreamWaQ Actor/CENet/Critic and open RSL-RL PPO implementation. Start with the PACE FlatStart task to acquire basic walking, then continue the newly created checkpoint through Forward, MidRough, and RoughGeo stages. Every stage keeps the official `PaceDCMotor`, 2 ms physics step, 10x control decimation, 225D actor history, 235D critic observation, and 12D action contract.

**Tech Stack:** Isaac Sim 5.1, Isaac Lab, frozen `rsl-rl-lib==3.0.1`, PyTorch CUDA, DreamWaQ CENet/PPO, official `pace_sim2real:PaceDCMotor`.

---

## Training Stages

```text
Stage 0 FlatStart: 500 iterations, 128 environments, random initialization
Stage 1 Forward:   500 iterations, resume Stage 0 checkpoint
Stage 2 MidRough:  500 iterations, resume Stage 1 checkpoint
Stage 3 RoughGeo:  500 iterations, resume Stage 2 checkpoint
```

The first run is deliberately small and observable. Production stage lengths may be increased only after the preceding stage passes its gates. The source remote `model_998.pt` is never used by this plan.

## Base Reward Contract

Keep the current DreamWaQ locomotion terms during this from-scratch phase:

```text
track_lin_vel_xy_exp, track_ang_vel_z_exp,
lin_vel_z_l2, ang_vel_xy_l2, flat_orientation_l2,
base_height_l2, action_rate_l2, dof_acc_l2,
joint_power, feet_air_time, termination/contact semantics,
terrain level curriculum
```

AMP is out of scope for this run. It must not be added until a from-scratch checkpoint passes all terrain gates.

## Hard Runtime Invariants

Every stage must print and record:

```text
checkpoint source: absent for Stage 0, explicit previous-stage checkpoint otherwise
PaceDCMotor class
PACE mean SHA-256 b2a0b709ffa74ff745d58e43034deaa7692458eacb20a1524cc7cb7ba9b41287
rsl-rl-lib 3.0.1
policy period 0.020 s
actor history 225D, critic 235D, actions 12D
finite observations, actions, torques, losses
```

## Acceptance Gates

### Stage 0 smoke gate

Run 2 iterations with 16 environments from random initialization. Require:

```text
no checkpoint load message
iteration starts at 0
actor/CENet/critic parameters are finite
losses are finite
new model_*.pt is saved
```

### Stage 0 walking gate

Run 500 iterations with 128 environments. Evaluate 64 environments for 2000 steps at commands `vx=0.20, 0.35, 0.50` and seeds `0,1,2`. Require no native crash/NaN, finite torques, and improving velocity tracking across the last 50 iterations. Do not advance if the policy only stands still.

### Terrain gates

For Forward, MidRough, and RoughGeo, evaluate 64 environments for 1200 steps with seeds `0,1,2`. Require finite behavior, no regression greater than 2x the prior stage termination rate, and terrain level advancement on at least one seed.

## Evidence

Each stage saves:

```text
stage manifest JSON
training log
checkpoint hash
checkpoint iteration
optimizer state count
last-50 reward/loss statistics
evaluation JSON with vx/vy/yaw, termination, torque, CENet, and joint-limit metrics
```

## Stop Conditions

Stop instead of advancing when:

```text
the launcher loads model_998 or any unrelated checkpoint
the first iteration is not 0 for Stage 0
PACE or RSL-RL hashes differ
losses contain NaN/Inf
the policy never produces forward motion after the walking stage
terrain termination regresses by more than 2x
```

## Implementation Checklist

- [ ] Add `run_windows_pace_dreamwaq_from_scratch.cmd` with no `--resume`, no `--checkpoint`, and explicit random-init stage configuration.
- [ ] Add a stage manifest writer and checkpoint/hash validator for newly generated checkpoints.
- [ ] Add tests proving Stage 0 command lines cannot reference `model_998.pt` or `GOGO_RESUME_PATH`.
- [ ] Run the 37-test fixed-runtime suite.
- [ ] Run Stage 0 smoke gate.
- [ ] Review smoke evidence before starting the 500-iteration walking stage.
