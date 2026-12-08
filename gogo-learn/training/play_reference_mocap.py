#!/usr/bin/env python3
"""回放 AMP_for_hardware 的 A1 动捕数据（JSON 格式）。"""
from __future__ import annotations

import argparse
import json
import math
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "D:/NVIDIA/IsaacLab"))
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

from isaaclab.app import AppLauncher

def build_parser():
    parser = argparse.ArgumentParser(description="Replay A1 mocap JSON data in IsaacLab GUI.")
    parser.add_argument("--motion", type=str, required=True, help="Path to mocap .txt JSON file")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--pause", type=float, default=0.0, help="Pause seconds between loops")
    AppLauncher.add_app_launcher_args(parser)
    return parser

args_cli = build_parser().parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import gymnasium as gym
from isaaclab.utils import math as math_utils
from isaaclab_tasks.utils import parse_env_cfg
import isaaclab_ext.a1_locomotion  # noqa

AMP_JOINT_ORDER = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)

# PyBullet: [FR(0-2), FL(3-5), RR(6-8), RL(9-11)] → Isaac: [FL, FR, RL, RR]
PYBULLET_TO_ISAAC = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]


def load_motion(path: str):
    data = json.loads(Path(path).read_text())
    frames = np.array(data["Frames"], dtype=np.float32)
    dt = float(data.get("FrameDuration", 0.021))
    return frames, dt


def main():
    frames, motion_dt = load_motion(args_cli.motion)
    num_frames = frames.shape[0]
    print(f"[INFO] Loaded {num_frames} frames, dt={motion_dt:.4f}s, duration={num_frames*motion_dt:.2f}s")

    env_cfg = parse_env_cfg(
        "Gogo-A1-PACE-DreamWaQ-AMP-Flat-Play-v0",
        device=args_cli.device,
        num_envs=1,
    )
    env = gym.make("Gogo-A1-PACE-DreamWaQ-AMP-Flat-Play-v0", cfg=env_cfg)
    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    joint_ids, resolved = robot.find_joints(list(AMP_JOINT_ORDER), preserve_order=True)
    print(f"[INFO] Joint order verified: {tuple(resolved) == AMP_JOINT_ORDER}")

    # sim.forward() is kinematic only; gravity is not applied.
    base_env.sim.play()
    frame_idx = 0
    direction = 1

    print("[INFO] Controls: close window or Ctrl+C to stop")
    while simulation_app.is_running():
        if args_cli.loop and frame_idx >= num_frames - 1:
            if args_cli.pause > 0:
                time.sleep(args_cli.pause)
            frame_idx = 0
        elif frame_idx >= num_frames:
            break

        f = frames[frame_idx]
        root_pos = torch.tensor(f[0:3], dtype=torch.float32, device=base_env.device).unsqueeze(0)
        root_quat_xyzw = torch.tensor(f[3:7], dtype=torch.float32, device=base_env.device)
        root_quat_wxyz = torch.cat([root_quat_xyzw[3:4], root_quat_xyzw[0:3]]).unsqueeze(0)

        # Joint positions: reorder PyBullet [FR,FL,RR,RL] → Isaac [FL,FR,RL,RR]
        jp_pybullet = f[7:19]
        jp_isaac = jp_pybullet[PYBULLET_TO_ISAAC]
        joint_pos = torch.tensor(jp_isaac, dtype=torch.float32, device=base_env.device).unsqueeze(0)

        # Joint velocities: also reorder (previously was zeros, causing stuttery replay)
        jv_pybullet = f[37:49]
        jv_isaac = jv_pybullet[PYBULLET_TO_ISAAC]
        joint_vel = torch.tensor(jv_isaac, dtype=torch.float32, device=base_env.device).unsqueeze(0)

        # Root velocity: body-frame linear + angular
        lin_vel_b = torch.tensor(f[31:34], dtype=torch.float32, device=base_env.device)
        ang_vel_b = torch.tensor(f[34:37], dtype=torch.float32, device=base_env.device)
        lin_vel_w = math_utils.quat_apply(root_quat_wxyz.squeeze(0), lin_vel_b).unsqueeze(0)
        ang_vel_w = math_utils.quat_apply(root_quat_wxyz.squeeze(0), ang_vel_b).unsqueeze(0)
        root_vel = torch.cat([lin_vel_w, ang_vel_w], dim=-1)

        root_pose = torch.cat([root_pos, root_quat_wxyz], dim=-1)
        robot.write_root_pose_to_sim(root_pose)
        robot.write_root_velocity_to_sim(root_vel)
        robot.write_joint_state_to_sim(joint_pos, joint_vel, joint_ids=joint_ids)
        base_env.scene.write_data_to_sim()
        base_env.sim.forward()
        simulation_app.update()

        if frame_idx % 10 == 0:
            # Extract attitude from quaternion (xyzw → rpy)
            qx, qy, qz, qw = f[3], f[4], f[5], f[6]
            roll = math.atan2(2*(qw*qx + qy*qz), 1 - 2*(qx*qx + qy*qy))
            pitch = math.asin(max(-1, min(1, 2*(qw*qy - qz*qx))))
            yaw = math.atan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
            rpy_deg = [math.degrees(v) for v in [roll, pitch, yaw]]

            lin_v = f[31:34]
            ang_v = f[34:37]
            jp = f[7:19]  # PyBullet order

            print(f"\r[{frame_idx:4d}/{num_frames}] "
                  f"RPY=({rpy_deg[0]:+6.1f},{rpy_deg[1]:+6.1f},{rpy_deg[2]:+6.1f})° "
                  f"V=({lin_v[0]:+5.2f},{lin_v[1]:+5.2f},{lin_v[2]:+5.2f}) "
                  f"W=({ang_v[0]:+5.2f},{ang_v[1]:+5.2f},{ang_v[2]:+5.2f}) "
                  f"h={f[2]:.3f}m", end="", flush=True)

            if frame_idx % 100 == 0:
                print(f"\n  Joints(FR,FL,RR,RL): "
                      f"FR({jp[0]:+.2f},{jp[1]:+.2f},{jp[2]:+.2f}) "
                      f"FL({jp[3]:+.2f},{jp[4]:+.2f},{jp[5]:+.2f}) "
                      f"RR({jp[6]:+.2f},{jp[7]:+.2f},{jp[8]:+.2f}) "
                      f"RL({jp[9]:+.2f},{jp[10]:+.2f},{jp[11]:+.2f})")

        frame_idx += 1
        time.sleep(motion_dt / max(args_cli.speed, 0.1))

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
