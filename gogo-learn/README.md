# gogo-learn

Reinforcement-learning project for Unitree A1 trot training in IsaacLab and
student policy deployment on ESP32-S3.

Current status:

- Requirements and architecture reviewed.
- Git initialized on `main`.
- A1 joint, action, gait phase, and student observation interface fixed in
  `configs/a1_interface.toml`.
- URDF joint validation is available without IsaacLab.
- Environment paths are tracked in `configs/environment.toml`.
- Execution progress is tracked in `docs/execution.md`.

Run the interface check:

```bash
python3 tools/check_joint_order.py
```

## A1 PACE motor flat retraining

The identified A1 motor parameters from
`/home/cb/a1_motor_id_flow_20260726_clean/results/fit` can be used by the
IsaacLab flat MLP tasks:

- `Gogo-A1-PACE-Flat-Robust-v0`: original flat robust MLP task with the fitted
  motor model.
- `Gogo-A1-PACE-Paper-Flat-v0`: fitted motor model plus simplified
  paper-inspired energy, joint-speed, touchdown, and non-foot-contact costs.
- `Gogo-A1-PACE-Paper-Flat-Speed-v0`: fine-tunes the paper flat policy for
  faster forward and reverse commands, with reverse velocity sampled up to
  `-0.85 m/s`.

Default motor inputs:

```text
A1_MOTOR_ID_ROOT=/home/cb/a1_motor_id_flow_20260726_clean
A1_PACE_FIT_PARAMETERS=results/fit/fit_parameters_readable.json
A1_PACE_FIT_MANIFEST=results/fit/a1_pace_fit_manifest.posthoc.json
A1_PACE_MEAN_PATH=results/fit/mean_199.pt
```

Start the paper-style flat retraining:

```bash
./training/train_a1_pace_flat.py
```

Continue from the completed paper flat checkpoint and fine-tune for speed,
especially reverse walking:

```bash
./training/train_a1_pace_speed.py
```

Fine-tune the speed policy with short randomized trunk impacts:

```bash
./training/train_a1_pace_impact.py
```

This resumes from the current `model_4900.pt` impact checkpoint and trains
`Gogo-A1-PACE-Paper-Flat-Speed-Impact-v0`. The impact event applies a
world-frame force/torque to `trunk` for `0.08-0.18 s`, with random horizontal
direction, small vertical component, and a force curriculum from roughly
`35-140 N`. The current fine-tune also tightens backward pitch/front-leg
posture and widens lateral command training. The regular play tasks disable
the impact events.

Play the latest speed fine-tuned policy with manual keyboard velocity commands:

```bash
./training/play_a1_pace_teleop.py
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

Notes: keep `TERM=xterm`; use this wrapper or `/home/cb/IsaacLab/isaaclab.sh -p`
so IsaacLab imports correctly. Before starting, close any old IsaacSim GUI that
is still running with an old checkpoint. Click the viewport before keyboard
control: Arrow keys move, `Z`/`X` yaw, `L` zeroes command, `Esc` exits. The
default wrapper checkpoint is:

```text
logs/rsl_rl/gogo_a1_pace_paper_flat_speed_v0/2026-07-26_22-25-15_pace_paper_flat_speed_back_ft_20260726_full/model_3298.pt
```

For IsaacLab PACE training/play, the identified `encoder_bias` is applied inside
the simulated PD actuator, matching the PACE controller
`Kp * (q_target - q_physical + encoder_bias) - Kd * qdot`. Equivalently, the
actuator computes the PD position error from the encoder-frame position
`q_encoder = q_physical - encoder_bias`.

On hardware, keep the same encoder-frame convention in the robot I/O adapter:

```text
q_algo = q_motor_encoder
q_target_motor_encoder = q_target_algo
```

Velocities do not get a constant offset.

Equivalent explicit command:

```bash
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  PYTHONPATH=/home/cb/gogo-learn ISAACLAB_PATH=/home/cb/IsaacLab \
  A1_MOTOR_ID_ROOT=/home/cb/a1_motor_id_flow_20260726_clean \
  GOGO_A1_LATENCY_MODEL=1 GOGO_A1_MAX_COMMAND_DELAY_MS=7.0 GOGO_A1_MAX_SENSOR_DELAY_MS=0.0 \
  GOGO_A1_SENSOR_NOISE_AND_FRICTION=1 GOGO_RUN_NAME=pace_paper_flat_20260726 \
  /home/cb/IsaacLab/isaaclab.sh -p /home/cb/gogo-learn/training/isaaclab_train.py \
  --task Gogo-A1-PACE-Paper-Flat-v0 --num_envs 4096 --max_iterations 2400 --headless
```

The full electrical motor power model from "Learning Agile and Dynamic Motor
Skills for Legged Robots" is approximated here by normalized torque squared plus
positive mechanical power, with a curriculum ramp to avoid early stand-still
solutions.

The local A1 URDF used by default is:

```text
/home/cb/urdf/unitree_ros/robots/a1_description/urdf/a1.urdf
```

Use `/home/cb/IsaacLab/isaaclab.sh -p` for IsaacLab PPO training and play
scripts so the simulator modules are on `PYTHONPATH`.

## Current DreamWaQ + AMP bundle

The current A1 DreamWaQ + AMP training layout, data contract, launcher
parameters, and reproducibility notes are documented in
`docs/current_training_bundle.md`. The active terrain continuation task is
`Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Curriculum-v0` and the checked-in AMP data
is the 31D actual-state manifest under
`data/amp/a1_pace_mpc_actual_complete_ramps_20261008_015343/`.
