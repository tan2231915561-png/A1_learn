#!/usr/bin/env python3
"""Replay one expanded A1 MPC AMP sequence frame by frame in IsaacLab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--sequence", default="first")
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--loop", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--start-frame", type=int, default=0)
parser.add_argument("--save-audit", type=Path, default=None)
parser.add_argument("--substeps", type=int, default=2,
                    help="Visual interpolation steps per recorded frame.")
parser.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

simulation_app = AppLauncher(args).app

import numpy as np
import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext
from isaaclab_assets.robots.unitree import UNITREE_A1_CFG

from gogo_learn.dreamwaq.amp_motion import AMP_JOINT_ORDER
from gogo_learn.dreamwaq.mpc_amp_replay import frame_index, load_replay_motion


def main() -> int:
    if not np.isfinite(args.speed) or args.speed <= 0.0:
        raise ValueError("--speed must be positive and finite")
    if args.substeps <= 0:
        raise ValueError("--substeps must be positive")
    motion = load_replay_motion(args.dataset / "manifest.json", sequence=args.sequence)
    if tuple(AMP_JOINT_ORDER) != tuple(motion_joint_names(args.dataset / "manifest.json")):
        raise RuntimeError("replay joint contract does not match DreamWaQ AMP order")

    sim = SimulationContext(sim_utils.SimulationCfg(dt=1.0 / motion.fps, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/GroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8))
    )
    robot_cfg = UNITREE_A1_CFG.replace(prim_path="/World/A1")
    robot_cfg.spawn.articulation_props.fix_root_link = False
    # This player displays recorded states.  PhysX motors must not fight the
    # state writes, and contact/gravity must not perturb the recorded pose.
    robot_cfg.actuators = {}
    robot_cfg.spawn.rigid_props.disable_gravity = True
    robot = Articulation(robot_cfg)
    sim.set_camera_view(eye=(2.8, 3.2, 1.8), target=(0.0, 0.0, 0.3))
    sim.reset()

    joint_ids_list, joint_names = robot.find_joints(list(AMP_JOINT_ORDER), preserve_order=True)
    if tuple(joint_names) != tuple(AMP_JOINT_ORDER):
        raise RuntimeError(f"A1 replay joint order mismatch: {joint_names}")
    joint_ids = torch.tensor(joint_ids_list, dtype=torch.long, device=robot.device)
    print("GOGO_A1_MPC_AMP_REPLAY_READY", flush=True)
    print({"sequence": motion.name, "style": motion.style, "frames": int(motion.joint_pos.shape[0]), "fps": motion.fps}, flush=True)

    ui_label = None
    if not getattr(args, "headless", False):
        import omni.ui as ui

        window = ui.Window("A1 MPC AMP replay", width=560, height=150)
        with window.frame:
            ui_label = ui.Label("loading")

    root_pose = robot.data.default_root_state[:, :7].clone()
    root_velocity = torch.zeros((1, 6), dtype=torch.float32, device=robot.device)
    joint_positions = robot.data.default_joint_pos.clone()
    joint_velocities = robot.data.default_joint_vel.clone()
    cursor = float(min(max(args.start_frame, 0), motion.joint_pos.shape[0] - 1))
    cursor_step = float(args.speed) / float(args.substeps)
    sim_dt = 1.0 / (motion.fps * float(args.substeps))
    wall_deadline = time.perf_counter()
    replayed_frames = 0
    first_frame = None
    last_frame = None
    while simulation_app.is_running() and (args.loop or cursor <= motion.joint_pos.shape[0] - 1):
        lower = int(np.floor(cursor))
        if args.loop:
            lower %= motion.joint_pos.shape[0]
            upper = (lower + 1) % motion.joint_pos.shape[0]
        else:
            lower = min(lower, motion.joint_pos.shape[0] - 1)
            upper = min(lower + 1, motion.joint_pos.shape[0] - 1)
        alpha = float(cursor - np.floor(cursor)) if upper != lower else 0.0

        def interpolate(array: np.ndarray) -> np.ndarray:
            return (1.0 - alpha) * array[lower] + alpha * array[upper]

        recorded_quat = motion.root_quat_xyzw[lower]
        root_quat_0 = torch.tensor(
            (recorded_quat[3], recorded_quat[0], recorded_quat[1], recorded_quat[2]),
            dtype=torch.float32,
            device=robot.device,
        )
        if upper != lower:
            next_quat = motion.root_quat_xyzw[upper]
            root_quat_1 = torch.tensor(
                (next_quat[3], next_quat[0], next_quat[1], next_quat[2]),
                dtype=torch.float32,
                device=robot.device,
            )
            root_quat_wxyz = math_utils.quat_slerp(root_quat_0, root_quat_1, alpha)
        else:
            root_quat_wxyz = root_quat_0
        root_pose[:, :3] = torch.as_tensor(interpolate(motion.root_pos), dtype=torch.float32, device=robot.device)
        root_pose[:, 3:7] = root_quat_wxyz
        root_quat_batch = root_quat_wxyz.unsqueeze(0)
        root_velocity[:, :3] = math_utils.quat_apply(
            root_quat_batch,
            torch.as_tensor(interpolate(motion.base_lin_vel), dtype=torch.float32, device=robot.device).unsqueeze(0),
        )
        root_velocity[:, 3:] = math_utils.quat_apply(
            root_quat_batch,
            torch.as_tensor(interpolate(motion.base_ang_vel), dtype=torch.float32, device=robot.device).unsqueeze(0),
        )
        joint_positions[:, joint_ids] = torch.as_tensor(interpolate(motion.joint_pos), dtype=torch.float32, device=robot.device)
        joint_velocities[:, joint_ids] = torch.as_tensor(interpolate(motion.joint_vel), dtype=torch.float32, device=robot.device)
        robot.write_root_pose_to_sim(root_pose)
        robot.write_root_velocity_to_sim(root_velocity)
        robot.write_joint_state_to_sim(joint_positions, joint_velocities)
        sim.step()
        robot.update(sim_dt)

        if first_frame is None:
            first_frame = lower
        last_frame = upper if alpha >= 0.999999 else lower
        replayed_frames += 1
        if ui_label is not None:
            ui_label.text = (
                f"{motion.name}  frame={lower + 1}/{motion.joint_pos.shape[0]}  gait={motion.gait_name[lower]}\n"
                f"cmd=({interpolate(motion.command_b)[0]:+.3f}, {interpolate(motion.command_b)[1]:+.3f}, {interpolate(motion.command_b)[2]:+.3f})  "
                f"v=({interpolate(motion.base_lin_vel)[0]:+.3f}, {interpolate(motion.base_lin_vel)[1]:+.3f}, {interpolate(motion.base_lin_vel)[2]:+.3f})"
            )
        if args.realtime and not getattr(args, "headless", False):
            wall_deadline += sim_dt / float(args.speed)
            time.sleep(max(0.0, wall_deadline - time.perf_counter()))
        if args.loop:
            cursor = (cursor + cursor_step) % motion.joint_pos.shape[0]
        else:
            cursor += cursor_step

    if args.save_audit is not None:
        args.save_audit.parent.mkdir(parents=True, exist_ok=True)
        args.save_audit.write_text(
            json.dumps(
                {
                    "schema": "gogo_a1_mpc_amp_replay_audit/v1",
                    "sequence": motion.name,
                    "style": motion.style,
                    "source_frames": int(motion.joint_pos.shape[0]),
                    "replayed_frames": replayed_frames,
                    "first_frame": first_frame,
                    "last_frame": last_frame,
                    "speed": float(args.speed),
                    "loop": bool(args.loop),
                    "source_root_displacement": float(np.linalg.norm(motion.root_pos[-1] - motion.root_pos[0])),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    sim.close()
    return 0


def motion_joint_names(manifest_path: Path) -> list[str]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = payload.get("joint_order")
    if not isinstance(names, list):
        raise ValueError("manifest joint_order is missing")
    return names


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
