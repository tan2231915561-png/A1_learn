# DreamWaQ + AMP A1 MPC Dataset Reference

This is the operational reference for the Unitree A1 MPC/NMPC demonstration
dataset used by DreamWaQ + AMP.

## Approved Dataset

Use this transition-augmented merged dataset for training and replay:

```text
C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn\data\amp\a1_pace_mpc_v3_actual_merged_state_transitions_20260912
```

Verified contents:

- 46 motion sequences, 11,387 frames, 11,341 transitions.
- 50 Hz sampling.
- All 11 styles: stand, forward_slow, forward_medium, forward_fast,
  backward, lateral_left, lateral_right, turn_left, turn_right, mixed_left,
  mixed_right.
- AMP state width 31 and AMP transition width 62.
- Actual simulated joint positions and velocities, not MPC references.
- Root pose, body velocity, feet, contacts, commands, torques, timestamps, and
  MPC references retained as replay/diagnostic fields.

New fine-grained forward sequences:

```text
a1_pace_mpc_v3_actual_mid_speed_20260909_clean_converted__mid_speed_0000_001  # 0.35 m/s
a1_pace_mpc_v3_actual_mid_speed_20260909_clean_converted__mid_speed_0000_002  # 0.45 m/s
a1_pace_mpc_v3_actual_mid_speed_20260909_clean_converted__mid_speed_0000_003  # 0.50 m/s
a1_pace_mpc_v3_actual_mid_speed_20260909_clean_converted__mid_speed_0000_004  # 0.55 m/s
a1_pace_mpc_v3_actual_mid_speed_20260909_clean_converted__mid_speed_0000_005  # 0.65 m/s
a1_pace_mpc_v3_actual_mid_speed_20260909_clean_converted__mid_speed_0000_006  # 0.70 m/s
```

Raw clean collection:

```text
C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn\data\amp\a1_pace_mpc_v3_actual_mid_speed_20260909_clean
```

Explicit state-transition records are also included. Each record keeps the
source plateau, smooth command transition, and target plateau as one sequence:

```text
transition_forward_to_backward
transition_backward_to_turn_left
transition_turn_left_to_turn_right
transition_forward_to_lateral_left
transition_lateral_right_to_turn_right
```

For AMP style matching, each transition NPZ is assigned its target stable style
so the existing runtime command/style contract remains unchanged. The source NPZ
metadata additionally records `transition_from` and `transition_to`.

Do not train with `a1_pace_mpc_v3_actual_mid_speed_20260909`. That earlier run
had the launch file's default `motion_starter` publishing `0.3 m/s` alongside
the collector and was excluded from the approved merged dataset.

## AMP State Contract

The discriminator consumes exactly 31 values per frame:

```text
amp_state = joint_pos(12) + base_lin_vel_body(3) + base_ang_vel_body(3)
            + joint_vel(12) + base_height(1)
```

Adjacent frames form a 62-value transition:

```text
amp_transition = concat(amp_state[t], amp_state[t + 1])
```

A1 joint order is fixed:

```text
FL_hip_joint, FL_thigh_joint, FL_calf_joint,
FR_hip_joint, FR_thigh_joint, FR_calf_joint,
RL_hip_joint, RL_thigh_joint, RL_calf_joint,
RR_hip_joint, RR_thigh_joint, RR_calf_joint
```

`joint_pos` and `joint_vel` are the measured simulated robot state after the
controller/PD update. MPC values are separate: `joint_pos_ref`,
`joint_vel_ref`, `root_pos_ref`, and `root_rpy_ref`.

Do not append diagnostic fields to `amp_state`. The loader must continue to
see `state_dim=31` and `transition_dim=62`.

Important NPZ fields include `time_s`, `joint_pos`, `joint_vel`,
`joint_pos_ref`, `joint_vel_ref`, `base_lin_vel`, `base_ang_vel`,
`base_height`, `root_pos`, `root_rpy`, `root_quat_xyzw`, `foot_pos_body`,
`foot_vel_body`, `foot_contact`, `command_b`, `torque`, `amp_state`, and
`amp_transition`.

## Scripts

Paths are relative to `gogo-learn`:

| Purpose | Script |
| --- | --- |
| Convert raw MPC CSV | `training/convert_mpc_csv_amp_dataset.py` |
| Merge v3 datasets | `training/merge_mpc_amp_datasets.py` |
| Audit manifest and NPZ | `training/audit_a1_mpc_amp_replay.py` |
| Replay one motion | `training/play_a1_mpc_amp_dataset.py` |
| IsaacLab AMP smoke | `training/smoke_dreamwaq_amp_system.py` |
| AMP loader | `gogo_learn/dreamwaq/amp_style.py` |
| CSV parser/state builder | `gogo_learn/dreamwaq/mpc_amp_dataset.py` |
| Replay payload loader | `gogo_learn/dreamwaq/mpc_amp_replay.py` |

ROS collection project and collector:

```text
/root/legged_mpc_amp
/root/legged_mpc_amp/src/legged_controllers/scripts/auto_amp_data_collector.py
```

## Collect More Data

Build ROS first:

```powershell
wsl.exe -d Ubuntu-20.04-UnitreeA1-Noetic -- bash -lc "cd /root/legged_mpc_amp; source /opt/ros/noetic/setup.bash; catkin build legged_controllers; source devel/setup.bash"
```

For collector-driven runs, always use `auto_start_gait:=false` so no second
publisher overwrites `/cmd_vel`. Use `mpc_lockstep:=true` so physics advances
only after the current NMPC solve completes.

The verified collector schedule was:

```text
forward_035:0.35:0.0:0.0:3.0
forward_045:0.45:0.0:0.0:3.0
forward_050:0.50:0.0:0.0:3.0
forward_055:0.55:0.0:0.0:3.0
forward_065:0.65:0.0:0.0:3.0
forward_070:0.70:0.0:0.0:3.0
forward_stop:0.0:0.0:0.0:3.0
```

Launch the collector with these essential arguments:

```text
amp_start_recording:=false
auto_start_gait:=false
mpc_lockstep:=true
mpc_lockstep_frequency:=50.0
--amp-log-dir /root/legged_mpc_amp/amp_data/<run>
--amp-log-prefix mid_speed
--manifest /root/legged_mpc_amp/amp_data/<run>/manifest.json
```

Collection rules:

- Segment format is `name:vx:vy:wz:duration`.
- Record at 50 Hz and keep `actual_state_valid=1` for every row.
- Keep enough duration for a stable plateau; 3 seconds was used here.
- Use smooth command ramps; do not interpolate raw controller records.

## Convert, Merge, and Audit

Convert a raw CSV directory:

```powershell
& "D:\NVIDIA\env_isaaclab\Scripts\python.exe" `
  training\convert_mpc_csv_amp_dataset.py `
  --source data\amp\<raw_run> `
  --output data\amp\<converted_run> `
  --min_frames 50 --source_fps 50 --target_fps 50
```

For explicit state-transition recordings, preserve the complete command sweep:

```powershell
& "D:\NVIDIA\env_isaaclab\Scripts\python.exe" `
  training\convert_mpc_csv_amp_dataset.py `
  --source data\amp\<transition_raw_run> `
  --output data\amp\<transition_converted_run> `
  --min_frames 100 --source_fps 50 --target_fps 50 `
  --preserve-transitions
```

Without `--preserve-transitions`, command ramps are intentionally split into
stable command segments and cross-style state changes would be lost.

Merge a new validated run with the approved complete dataset:

```powershell
& "D:\NVIDIA\env_isaaclab\Scripts\python.exe" `
  training\merge_mpc_amp_datasets.py `
  --source data\amp\a1_pace_mpc_v3_actual_merged_mid_speed_20260909\manifest.json `
  --source data\amp\<converted_run>\manifest.json `
  --output data\amp\<merged_run>
```

Audit a partial converted run:

```powershell
& "D:\NVIDIA\env_isaaclab\Scripts\python.exe" `
  training\audit_a1_mpc_amp_replay.py `
  --dataset data\amp\<converted_run> `
  --report outputs\amp_reviews\<converted_run>_audit.json `
  --allow-missing-styles
```

Audit the final merged dataset without `--allow-missing-styles`:

```powershell
& "D:\NVIDIA\env_isaaclab\Scripts\python.exe" `
  training\audit_a1_mpc_amp_replay.py `
  --dataset data\amp\<merged_run> `
  --report outputs\amp_reviews\<merged_run>_audit.json
```

Acceptance criteria:

- Audit exits with code 0 and reports `passed: true`.
- Manifest schema is `gogo_a1_pace_amp/v3`.
- `amp_state_source` is `actual_robot_state`.
- State/transition dimensions are 31/62 and FPS is 50.0.
- All numeric NPZ fields are finite.
- All 11 required styles are present in the final merge.
- `sequence_lengths` preserves boundaries and aggregate timestamps are valid.

## Replay

Use `--substeps 1` for frame-accurate replay without interpolation:

```powershell
& "D:\NVIDIA\env_isaaclab\Scripts\python.exe" `
  training\play_a1_mpc_amp_dataset.py `
  --dataset data\amp\a1_pace_mpc_v3_actual_merged_mid_speed_20260909 `
  --sequence "a1_pace_mpc_v3_actual_mid_speed_20260909_clean_converted__mid_speed_0000_006" `
  --no-loop --speed 1.0 --substeps 1 --realtime
```

`--substeps 2` is a visually smoother interpolation mode and is not an exact
one-record-per-frame display. For non-interactive checking, add:

```text
--no-loop --headless --save-audit outputs/amp_reviews/replay.json
```

## DreamWaQ + AMP Check

The PACE actuator model requires these environment variables:

```powershell
$env:A1_PACE_FIT_MANIFEST = "D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\pace-sim2real\logs\pace\a1\26_08_13_14-55-03\a1_pace_fit_manifest.posthoc.json"
$env:A1_PACE_REPOSITORY_ROOT = "D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\pace-sim2real"
```

Run the IsaacLab system smoke test:

```powershell
& "D:\NVIDIA\env_isaaclab\Scripts\python.exe" `
  training\smoke_dreamwaq_amp_system.py `
  --task Gogo-A1-PACE-DreamWaQ-AMP-v0 `
  --num-envs 2 --steps 2 --headless --device cuda
```

Expected results: reset succeeds, the AMP observation group has shape
`(31,)`, rollout steps succeed, and the process exits with code 0.

Pure loader check:

```powershell
& "D:\NVIDIA\env_isaaclab\Scripts\python.exe" -c "from gogo_learn.dreamwaq.amp_style import AMPExpertDataset; d=AMPExpertDataset(r'data\amp\a1_pace_mpc_v3_actual_merged_mid_speed_20260909\manifest.json', device='cpu'); print(d.state_dim, d.style_names, sum(v[0].shape[0] for v in d.transitions.values()))"
```

Expected output includes `31`, all 11 styles, and `9159` transitions.

The default AMP configuration in
`isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py` points to the approved
merged manifest. For comparisons, override it explicitly:

```powershell
$env:GOGO_AMP_MANIFEST = "C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn\data\amp\a1_pace_mpc_v3_actual_merged_mid_speed_20260909\manifest.json"
```

Before resuming a checkpoint, verify its stored AMP manifest hash matches the
selected manifest. Treat a changed manifest as a new AMP data configuration.

## Agent Rules

1. Use actual measured state for AMP experts; references stay diagnostic.
2. Use `mpc_lockstep=true` during collection.
3. Use `auto_start_gait=false` during collector-driven collection.
4. Never create transitions across sequence boundaries.
5. Use `substeps=1` when claiming exact replay.
6. A partial forward-only run is not a complete training dataset; merge and run
   the full audit first.
7. Missing PACE fit variables are an environment setup failure, not an AMP
   dataset failure.

## Verification Record

The approved `a1_pace_mpc_v3_actual_merged_state_transitions_20260912`
dataset was reverified on 2026-10-07:

- The ordered catalog contains all 46 motion sequences, 11,387 frames, and
  11,341 transitions.
- Full MuJoCo headless replay completed all 46 sequences and displayed exactly
  11,387 frames without advancing dynamics.
- Catalog, replay-loader, interpolation, binding, and CLI regression tests
  passed with 31D AMP states, 62D transitions, and all 11 styles.

Historical collection and predecessor-dataset verification from 2026-09-09:

- Clean A1 ROS/Gazebo lockstep collection: 1,615 raw frames at 49.1 Hz.
- All raw `actual_state_valid` values equal to 1.
- Base height and attitude remained finite and stable.
- New partial conversion audit passed.
- The predecessor merged replay audit passed for all 41 motions.
- AMP loader loaded 31D states, 62D transitions, all 11 styles, and 9,159
  transitions.
- IsaacLab AMP system smoke passed reset and rollout on CUDA.

## MuJoCo Kinematic Replay

The approved A1 AMP state-transition dataset can be replayed directly into the
Unitree A1 MuJoCo Menagerie model. This is kinematic playback: recorded root
pose, root velocities, joint positions, and joint velocities are written into
one `MjData`, followed by `mj_forward`. MuJoCo dynamics are not advanced, and
the player does not use `mj_step`.

Use the Anaconda interpreter below. It contains MuJoCo 3.6.0; the IsaacLab
interpreter does not contain the MuJoCo package required by this player.

```powershell
$repo = "C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn"
$python = "C:\Users\22319\anaconda3\python.exe"
$dataset = "$repo\data\amp\a1_pace_mpc_v3_actual_merged_state_transitions_20260912"
$model = "D:\A1_DreamWaq\My_unitree_go2_gym\third_party\mujoco_mpc\build\_deps\menagerie-src\unitree_a1\scene.xml"

Set-Location $repo
```

List all 46 motions without loading MuJoCo or opening a viewer:

```powershell
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --list
```

`--list` is a catalog-only mode. It may be combined only with `--dataset` (or
normal `--help`); selectors and playback options are rejected explicitly.

Play one-based catalog entry 1, the transition sequence by its unique suffix,
all `forward_medium` motions, or all 46 motions in manifest order:

```powershell
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --index 1
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --sequence transition_forward_to_backward
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --style forward_medium
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --all --pause-between 0.5
```

The command-line options are:

- `--dataset PATH`: dataset directory or `manifest.json`; defaults to the
  approved repo-relative dataset above.
- `--model PATH`: Unitree A1 `scene.xml`; required for playback and not needed
  with `--list`.
- `--list`: print one-based index, style, frame count, duration, and full name,
  then exit.
- Exactly one selector may be used: `--index N`, `--sequence NAME`, `--style
  STYLE`, or `--all`. Without a selector, the first motion is selected.
  Sequence selection checks exact names first, then a unique substring/suffix.
- `--speed FLOAT`: positive playback speed multiplier; default `1.0`.
- `--pause-between FLOAT`: non-negative real-time hold at sequence boundaries;
  default `1.0` seconds.
- `--repeat N`: positive finite number of selected-set repetitions; default
  `1`.
- `--loop`: repeat the selected set until the viewer closes or Escape is
  pressed; it cannot be combined with `--repeat` other than `1`.
- `--substeps N`: positive interpolated displays per source interval; default
  `1`. With `1`, each recorded 50 Hz frame is displayed exactly once.
- `--origin local|recorded`: subtract each sequence's initial X/Y root
  position while preserving Z (`local`, default), or keep recorded positions.
- `--start-frame N`: non-negative zero-based start frame; valid only when one
  motion is selected.
- `--headless`: create no passive viewer or renderer, for automation and smoke
  tests.
- `--max-frames N`: stop after a positive number of displayed frames.
- `--no-realtime`: disable frame and boundary sleeps.

While the passive viewer is open, keyboard controls are:

- `Space`: pause or resume.
- `N` or Right Arrow: select the next motion.
- `P` or Left Arrow: select the previous motion.
- `R`: restart the current motion.
- `Escape`: stop playback and close the viewer.

For bounded headless verification:

```powershell
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --index 1 --headless --max-frames 10 --no-realtime
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --all --headless --max-frames 100 --no-realtime
```

Successful playback ends with a line beginning
`GOGO_A1_MPC_AMP_MUJOCO_DONE displayed_frames=<N> completed_sequences=<N>`.
