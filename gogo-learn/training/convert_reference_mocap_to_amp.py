#!/usr/bin/env python3
"""Convert AMP_for_hardware mocap JSON to our 43D NPZ format."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


# PyBullet [FR(0-2), FL(3-5), RR(6-8), RL(9-11)] → Isaac [FL, FR, RL, RR]
PYBULLET_TO_ISAAC = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]

# 43D: joint_pos(12) + foot_pos(12) + lin_vel(3) + ang_vel(3) + joint_vel(12) + height(1)
AMP_STATE_DIM = 43


def convert_motion(json_path: Path) -> dict:
    data = json.loads(json_path.read_text())
    frames = np.array(data["Frames"], dtype=np.float32)
    n = frames.shape[0]

    root_pos = frames[:, 0:3]
    root_quat_xyzw = frames[:, 3:7]

    # Reorder from PyBullet to Isaac
    joint_pos = frames[:, 7:19][:, PYBULLET_TO_ISAAC]
    foot_pos = frames[:, 19:31][:, PYBULLET_TO_ISAAC]
    lin_vel = frames[:, 31:34]
    ang_vel = frames[:, 34:37]
    joint_vel = frames[:, 37:49][:, PYBULLET_TO_ISAAC]
    foot_vel = frames[:, 49:61][:, PYBULLET_TO_ISAAC]

    base_height = root_pos[:, 2:3]

    # Build 43D AMP state
    amp_state = np.concatenate([
        joint_pos, foot_pos, lin_vel, ang_vel, joint_vel, base_height
    ], axis=1).astype(np.float32)

    # Build transition (current + next)
    amp_transition = np.concatenate([
        amp_state[:-1], amp_state[1:]
    ], axis=1).astype(np.float32)

    # Estimate commands from actual velocities (body frame)
    command_b = lin_vel.copy()
    command_b[:, 2] = ang_vel[:, 2]  # yaw rate from angular velocity

    # Estimate foot contact from vertical velocity (low velocity = contact)
    foot_vel_norm = np.linalg.norm(foot_vel.reshape(n, 4, 3), axis=2)
    foot_contact = (foot_vel_norm < 0.5).astype(bool)

    return {
        "schema": np.array("gogo_a1_pace_amp/v4"),
        "name": np.array(json_path.stem),
        "style": np.array("mocap"),
        "fps": np.array(1.0 / float(data.get("FrameDuration", 0.021)), dtype=np.float32),
        "joint_names": np.array([
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
            "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        ]),
        "foot_names": np.array(["FL", "FR", "RL", "RR"]),
        "time_s": np.arange(n, dtype=np.float32) * float(data.get("FrameDuration", 0.021)),
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "base_lin_vel": lin_vel,
        "base_ang_vel": ang_vel,
        "base_height": base_height.squeeze(-1),
        "root_pos": root_pos,
        "root_quat_xyzw": root_quat_xyzw,
        "foot_pos_body": foot_pos,
        "foot_vel_body": foot_vel,
        "foot_contact": foot_contact,
        "command_b": command_b,
        "torque": np.zeros((n, 12), dtype=np.float32),
        "gait_name": np.array(["mocap"] * n),
        "amp_state": amp_state,
        "amp_transition": amp_transition,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True, help="Directory with mocap .txt files")
    parser.add_argument("--output", type=str, required=True, help="Output NPZ directory")
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    files = sorted(source.glob("*.txt"))
    print(f"Found {len(files)} motion files")

    saved_files = []
    for f in files:
        data = convert_motion(f)
        out_name = f"mocap__{f.stem}.npz"
        np.savez(output / out_name, **data)
        saved_files.append(out_name)
        print(f"  {f.stem}: {data['joint_pos'].shape[0]} frames, "
              f"amp_state={data['amp_state'].shape}, "
              f"duration={data['time_s'][-1]:.1f}s")

    # Create manifest
    manifest = {
        "schema": "gogo_a1_pace_amp/v4",
        "amp_state_source": "mocap",
        "amp_state_dim": AMP_STATE_DIM,
        "amp_transition_dim": AMP_STATE_DIM * 2,
        "fps": 47.6,
        "styles": {"mocap": saved_files},
        "joint_order": "FL_FR_RL_RR",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved {len(saved_files)} files to {output}")
    print(f"Manifest: {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
