# DreamWaQ Legged-Gym AMP Fine-Tuning Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** First train a PACE-backed DreamWaQ policy to walk reliably over progressively harder terrain, then disable only the temporary locomotion-shaping rewards and jointly fine-tune the policy with an AMP discriminator without losing terrain competence.

**Architecture:** Keep the DreamWaQ actor, CENet, critic, official PACE motor, observation contract, and terrain curriculum. Split rewards into an explicit `base locomotion` profile and an `AMP fine-tune` profile. The base profile is used until walking and terrain gates pass; the AMP profile removes only the temporary gait-start rewards, preserves task/safety rewards, and adds AMP reward plus an old-policy regularizer. Actor, critic, and AMP discriminator are updated alternately; PACE remains fixed.

**Tech Stack:** Isaac Sim 5.1, Isaac Lab, frozen `rsl-rl-lib==3.0.1`, DreamWaQ CENet/PPO, official `pace_sim2real:PaceDCMotor`, Legged-Gym-style reward decomposition, GPU evaluation, TensorBoard/JSON metrics.

---

## Reference Design

The open-source AMP for Hardware A1 implementation keeps AMP inside the PPO training configuration: task reward terms, reference motion data, discriminator settings, and PPO are run by the same training entry point. NVIDIA ASE separates low-level AMP controller pre-training from later high-level task training; in that later phase the low-level controller is frozen. This plan follows the first pattern because this project needs one DreamWaQ policy to retain terrain adaptation while gaining a more natural gait.

## Reward Profiles

### Base locomotion profile

Keep these rewards while acquiring stable walking:

```text
track_lin_vel_xy_exp       +1.00  primary command tracking
track_ang_vel_z_exp        +0.50  heading/yaw tracking
lin_vel_z_l2               -2.00  suppress vertical bouncing
ang_vel_xy_l2              -0.05  suppress roll/pitch angular motion
flat_orientation_l2        -0.20  upright body posture
base_height_l2              -1.00  keep nominal trunk height
action_rate_l2              -0.01  smooth commands
dof_acc_l2                  -2.5e-7 smooth joint acceleration
joint_power                -2.0e-5 avoid wasteful/high-energy motion
feet_air_time               +0.10  encourage alternating steps
termination_penalty          0.00  keep the existing timeout/contact semantics
terrain_levels curriculum     ON   progressive terrain difficulty
```

The exact existing environment values remain authoritative; the table is the named contract and must be emitted in the run manifest.

### AMP fine-tune profile

Disable only the temporary rewards whose primary purpose is to bootstrap walking:

```text
feet_air_time                 OFF  AMP should learn timing/style from references
forward_velocity               OFF  do not duplicate velocity shaping
commanded_stuck                OFF  avoid conflict with style reward
pace_action_rate_symmetry      OFF  do not hard-code a gait that AMP is meant to shape
pace_action_rate_soft_limit    OFF  retain safety through actuator/action limits instead
```

Preserve these task and safety terms:

```text
track_lin_vel_xy_exp          ON   terrain/task competence
track_ang_vel_z_exp           ON   command following
lin_vel_z_l2                  ON   body stability
ang_vel_xy_l2                 ON   body stability
flat_orientation_l2           ON   prevent unnatural collapse
base_height_l2                ON   preserve terrain clearance
action_rate_l2                ON   smoothness regularization
dof_acc_l2                    ON   physical smoothness
joint_power                   ON   motor/energy regularization
termination/contact handling ON   safety and fall detection
terrain curriculum            ON   terrain adaptation must remain active
```

Add:

```text
amp_style_reward = lambda_amp * discriminator_reward
old_policy_kl   = lambda_kl  * KL(policy_new || policy_base_checkpoint)
```

Start `lambda_amp=0.05`, ramp to `0.10`, `0.20`, and only then consider `0.30`. Start `lambda_kl=0.02`; do not remove it until two consecutive evaluation windows show no terrain regression.

## Acceptance Test Collection

Every run writes a JSON record containing checkpoint hash, PACE manifest/mean hashes, task, reward profile, seed, terrain rows/cols/difficulty, AMP weight, KL weight, environment count, and RSL-RL version.

### Test A: base flat walking

```text
task: PACE DreamWaQ FlatStart
num_envs: 64
steps: 2000
commands: vx=0.20, 0.35, 0.50; vy=0; yaw=0
seeds: 0, 1, 2
```

Pass gates:

```text
finite obs/actions/torques: 100%
fall/contact termination: <= 2% of env episodes
vx tracking error at 0.35 m/s: <= 0.12 m/s
action_abs_max: <= 20
no joint-limit violation fraction: <= 10%
```

### Test B: terrain curriculum

```text
tasks: Forward -> MidRough -> RoughGeo
num_envs: 64
steps: 1200 per stage
seeds: 0, 1, 2
```

Pass gates:

```text
no native crash or non-finite value
terrain level advances from initialization on at least one seed
base-contact termination does not exceed the saved base-policy baseline by >2x
vx tracking error does not increase by >25% from FlatStart
```

### Test C: style quality

```text
task: MidRough-Play with fixed terrain tiles
num_envs: 16
steps: 1500
commands: vx=0.20, 0.35; yaw=-0.40, 0, +0.40
```

Record:

```text
stride frequency and variance
left/right foot phase asymmetry
foot clearance and foot speed
base-height variance
action-rate RMS
torque RMS and peak
AMP discriminator score on policy/reference batches
```

Pass gates are relative to the base checkpoint: action-rate RMS and torque RMS must not increase by >15%; terrain termination must not exceed 2x; discriminator score must improve while command tracking remains within Test B limits.

### Test D: regression and resume

```text
source checkpoint: model_998 or the last base-profile checkpoint
resume: optimizer included
num_envs: 128
iterations: 2 smoke, then 100 production
```

Require iteration monotonicity, changed actor/CENet/critic parameters, non-empty optimizer state, finite losses, unchanged PACE hashes, and a new checkpoint saved outside the source snapshot. A candidate is rejected if the same-seed Test B termination count increases.

## Three Review Gates Before Training

### Review 1: algorithm and reward audit

- [ ] Confirm every reward in the two profiles is explicitly enabled/disabled.
- [ ] Confirm AMP reward does not replace task reward.
- [ ] Confirm PACE, terrain curriculum, observations, action scale, and CENet dimensions are unchanged.
- [ ] Confirm the discriminator input uses the same joint order and timing as the policy/reference data.
- [ ] Confirm no external actuator delay is enabled because PACE has internal delay.

### Review 2: code and test audit

- [ ] Add failing tests for reward-profile contents, AMP/task reward composition, checkpoint loading, and discriminator batch shapes.
- [ ] Add the minimal implementation and make all focused tests pass under the fixed RSL-RL 3.0.1 launcher.
- [ ] Run the complete 37-test regression suite.
- [ ] Run Test A and Test B on the frozen base checkpoint before changing AMP code; save baseline metrics.

### Review 3: pilot and safety audit

- [ ] Run 2-iteration AMP smoke training with `lambda_amp=0.05`, `lambda_kl=0.02`, 128 environments.
- [ ] Verify finite losses, discriminator accuracy not saturated at 0/100%, and actor/CENet/critic updates.
- [ ] Run Test A/B/C on the smoke checkpoint.
- [ ] Reject and debug any terrain or termination regression before increasing `lambda_amp` or starting the 100-iteration run.

## Explicit Stop Conditions

Do not start AMP production training when any of these is true:

```text
base walking gates are not met
reward profile cannot be printed and hashed
AMP reference/policy feature dimensions differ
discriminator saturates without useful reward
model_999-style termination regression is present
PACE manifest/mean hash or RSL-RL version differs
```

## Self-Review

- Spec coverage: normal walking, completed terrain training, disabling bootstrap-only rewards, AMP fine-tuning, test collection, and three reviews each have explicit tasks or gates.
- Placeholder scan: no TODO/TBD implementation placeholders are used.
- Type consistency: all tasks use the existing PACE DreamWaQ 225D/235D/12D contract and the fixed 2 ms x 10 timing.
