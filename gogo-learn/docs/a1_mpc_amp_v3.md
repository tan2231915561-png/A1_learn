# A1 MPC AMP v3

This dataset is collected from the repaired A1 NMPC/WBC ROS/Gazebo project and
is formatted for the DreamWaQ AMP contract.

The discriminator input is exactly 31 values per frame:

```text
dof_pos(12) + base_lin_vel_b(3) + base_ang_vel_b(3) + dof_vel(12) + base_height(1)
```

Adjacent frames form a 62-value AMP transition. The NPZ files also retain root
pose/quaternion, foot kinematics, contact state, command, torque, gait label,
timestamps, and sequence boundaries for replay and diagnostics. These extra
fields are not appended to the 31-value discriminator state.

The v3 AMP state is built from the actual simulated robot state after the
controller/PD update: `joint_pos`, `joint_vel`, root velocity, and base height.
The MPC reference values are retained separately as `joint_pos_ref`,
`joint_vel_ref`, `root_pos_ref`, and `root_rpy_ref`. A raw CSV is accepted only
when it contains `q_actual*`, `dq_actual*`, `base_actual_*`, and
`actual_state_valid=1` for every frame.

## Collect

Build the repaired ROS workspace first:

```powershell
wsl.exe -d Ubuntu-20.04-UnitreeA1-Noetic -- bash -lc "cd /root/legged_mpc_amp; source /opt/ros/noetic/setup.bash; catkin build legged_controllers; source devel/setup.bash"
```

Run the full A1 command collection:

```powershell
wsl.exe -d Ubuntu-20.04-UnitreeA1-Noetic -- bash -lc "cd /root/legged_mpc_amp; source /opt/ros/noetic/setup.bash; ROBOT_TYPE=a1 GAZEBO_GUI=false GAZEBO_HEADLESS=true GAZEBO_PAUSED=true bash scripts/collect_trot_amp_data.sh"
```

The script writes raw CSV files and a collection manifest under
`/root/legged_mpc_amp/amp_data/auto_trot_<timestamp>`.

## Convert

Copy the raw CSV directory to `gogo-learn/data/amp/mpc_raw_csv/<run>` and run:

```powershell
D:\NVIDIA\env_isaaclab\Scripts\python.exe training\convert_mpc_csv_amp_dataset.py `
  --source data\amp\mpc_raw_csv\run_20260909_a1_mpc_amp `
  --output data\amp\a1_pace_mpc_v3
```

The converter creates:

```text
data/amp/a1_pace_mpc_v3/manifest.json
data/amp/a1_pace_mpc_v3/*.npz
data/amp/a1_pace_mpc_v3/isaaclab_motions.npz
```

The default DreamWaQ AMP runner points to this v3 manifest.

## Merge validated actual-state runs

Merge the base actual-state run and the extended speed/direction run without
creating transitions across source sequence boundaries:

```powershell
D:\NVIDIA\env_isaaclab\Scripts\python.exe training\merge_mpc_amp_datasets.py `
  --source data\amp\a1_pace_mpc_v3_actual\manifest.json `
  --source data\amp\a1_pace_mpc_v3_actual_extended_20260909\manifest.json `
  --output data\amp\a1_pace_mpc_v3_actual_merged_20260909
```

The merged manifest must report `amp_state_source=actual_robot_state`, all 11
required styles, and an aggregate `sequence_lengths.sum()` equal to the number
of aggregate frames before it is used for training.

## Audit

```powershell
D:\NVIDIA\env_isaaclab\Scripts\python.exe training\audit_a1_mpc_amp_replay.py `
  --dataset data\amp\a1_pace_mpc_v3 `
  --report outputs\amp_reviews\a1_mpc_v3_replay_audit.json
```

The audit requires schema v3, 31D state, 62D transition, finite values,
normalized quaternions, strictly increasing time, complete motion coverage,
and positive forward displacement.

## Replay

Replay a selected motion in IsaacLab:

```powershell
D:\NVIDIA\env_isaaclab\Scripts\python.exe training\play_a1_mpc_amp_dataset.py `
  --dataset data\amp\a1_pace_mpc_v3 `
  --sequence forward_fast_000 `
  --speed 1.0
```

Use `--no-loop --headless --save-audit outputs/amp_reviews/replay_run.json`
for an automated finite replay. A successful process prints
`GOGO_A1_MPC_AMP_REPLAY_READY` and replays root pose, root velocity, joint
position, and joint velocity frame by frame.
