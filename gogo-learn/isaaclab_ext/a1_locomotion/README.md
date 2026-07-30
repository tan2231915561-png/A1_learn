# IsaacLab A1 Locomotion Extension

Project-local manager-based IsaacLab tasks for the deployable A1 student policy.

Registered tasks:

- `Gogo-A1-Flat-Student-v0`
- `Gogo-A1-Flat-Student-Play-v0`
- `Gogo-A1-Flat-Fast-Elegant-v1`
- `Gogo-A1-Flat-Fast-Elegant-Play-v1`
- `Gogo-A1-Flat-Fast-Robust-v2`
- `Gogo-A1-Flat-Fast-Robust-Play-v2`
- `Gogo-A1-PACE-Flat-Robust-v0`
- `Gogo-A1-PACE-Flat-Robust-Play-v0`
- `Gogo-A1-PACE-Paper-Flat-v0`
- `Gogo-A1-PACE-Paper-Flat-Play-v0`
- `Gogo-A1-PACE-Paper-Flat-Speed-v0`
- `Gogo-A1-PACE-Paper-Flat-Speed-Play-v0`
- `Gogo-A1-PACE-Paper-Flat-Speed-Impact-v0`
- `Gogo-A1-PACE-Paper-Flat-Speed-Impact-Play-v0`
- `Gogo-Dog-Servo-Flat-Fast-Elegant-v1`
- `Gogo-Dog-Servo-Flat-Fast-Elegant-Play-v1`
- `Gogo-A1-Stair-Climb-v0`
- `Gogo-A1-Stair-Climb-Play-v0`

The actor observation contract is fixed at 47 values:

```text
projected_gravity[3]
base_ang_vel / IMU gyro[3]
joint_pos[12]
joint_vel[12]
last_action[12]
velocity_command[3]
gait_phase_sin_cos[2]
```

The critic keeps a privileged 48-value group that includes true base linear
velocity. Actor and critic networks are ReLU MLPs with hidden dimensions
`[128, 128, 128]` for easier embedded inference.

## A1 PACE motor flat gait

The PACE tasks load the identified A1 motor parameters from
`/home/cb/a1_motor_id_flow_20260726_clean/results/fit/fit_parameters_readable.json`
through `pace_actuator_cfg.py`. The loader verifies the `PASS` manifest and
`mean_199.pt` SHA when those files are present, then installs a
`PaceBiasedDCMotorCfg` with:

- fitted armature, static/dynamic friction, and viscous friction per joint
- fitted encoder bias applied inside the PD law as `q_encoder = q_physical - encoder_bias`
- `Kp=25`, `Kd=2`
- `effort_limit=saturation_effort=33.5`
- `velocity_limit=21.0`
- physics `dt=0.002`, control `decimation=10`

`Gogo-A1-PACE-Flat-Robust-v0` keeps the original flat robust rewards and only
changes the actuator model. `Gogo-A1-PACE-Paper-Flat-v0` additionally changes
the reward set:

- disables `feet_air_time` and old `dof_torques_l2`
- disables fixed trot pair timing and keeps only a weak phase-contact guide
- keeps speed tracking, orientation, height, action-rate, acceleration,
  foot-clearance, foot-drag, and foot-slip terms
- adds simplified energy, joint-speed soft limit, touchdown velocity, and
  non-foot collision penalties with a curriculum ramp

Train:

```bash
./training/train_a1_pace_flat.py
```

Or explicitly:

```bash
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  PYTHONPATH=/home/cb/gogo-learn ISAACLAB_PATH=/home/cb/IsaacLab \
  A1_MOTOR_ID_ROOT=/home/cb/a1_motor_id_flow_20260726_clean \
  GOGO_A1_LATENCY_MODEL=1 GOGO_A1_MAX_COMMAND_DELAY_MS=7.0 GOGO_A1_MAX_SENSOR_DELAY_MS=0.0 \
  GOGO_A1_SENSOR_NOISE_AND_FRICTION=1 GOGO_RUN_NAME=pace_paper_flat_20260726 \
  /home/cb/IsaacLab/isaaclab.sh -p /home/cb/gogo-learn/training/isaaclab_train.py \
  --task Gogo-A1-PACE-Paper-Flat-v0 --num_envs 4096 --max_iterations 2400 --headless
```

Play/export:

```bash
GOGO_CHECKPOINT=/path/to/model.pt \
  python training/isaaclab_play.py --task Gogo-A1-PACE-Paper-Flat-Play-v0 --num_envs 50
```

Latest recommended PACE impact GUI play:

```bash
cd /home/cb/gogo-learn
env TERM=xterm DISPLAY=:1 \
  GOGO_DISTURBANCE_GUI=1 GOGO_EPISODE_LENGTH_S=120 \
  ./training/play_a1_pace_teleop.py \
  --task Gogo-A1-PACE-Paper-Flat-Speed-Impact-Play-v0 \
  --checkpoint /home/cb/gogo-learn/logs/rsl_rl/gogo_a1_pace_paper_flat_speed_impact_v0/2026-07-28_03-09-24_pace_foot_resistance_from4496_20260728/model_4900.pt \
  --num_envs 1
```

Always set `TERM=xterm`. Use this wrapper or `/home/cb/IsaacLab/isaaclab.sh -p`;
running with the wrong Python can fail to import `isaaclab`.

## Servo dog flat gait

`Gogo-Dog-Servo-Flat-Fast-Elegant-v1` is the 7 kgf*cm servo-dog retarget of
the existing A1 flat fast/elegant MLP task. It keeps plane terrain, 47-value
actor observations, a 12-action joint-position policy, and a 256x256x256 ReLU
PPO actor/critic. The MJCF is loaded from `assets/dog/dog.xml`; the training
copy omits the embedded floor because IsaacLab creates the ground plane.
The dog task does not use foot contact force observations or foot-contact-force
rewards; the contact sensor is restricted to the base body for fall termination.

Train:

```bash
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  PYTHONPATH=/home/cb/gogo-learn ISAACLAB_PATH=/home/cb/IsaacLab \
  GOGO_RUN_NAME=dog_servo_flat_fast_elegant_v1 \
  /home/cb/IsaacLab/isaaclab.sh -p \
  /home/cb/gogo-learn/training/isaaclab_train.py \
  --task Gogo-Dog-Servo-Flat-Fast-Elegant-v1 \
  --num_envs 2048 \
  --max_iterations 5000 \
  --headless
```

Play:

```bash
GOGO_CHECKPOINT=/path/to/model.pt ./training/play_dog_flat.py
```

## Stair climb

`Gogo-A1-Stair-Climb-v0` trains on a generated one-direction staircase with a
flat approach, three large risers, and an upper platform. The actor does not use
foot contact force observations. Its stair-climb observation terms are:

```text
projected_gravity[3]
base_ang_vel / IMU gyro[3]
base_lin_acc / IMU accel approximation[3]
joint_pos[12]
joint_vel[12]
motor_power_percent[12]
last_action[12]
velocity_command[3]
```

Train:

```bash
python training/isaaclab_train.py --task Gogo-A1-Stair-Climb-v0 --num_envs 4096 --headless
```

Play:

```bash
python training/isaaclab_play.py --task Gogo-A1-Stair-Climb-Play-v0 --num_envs 50
```
