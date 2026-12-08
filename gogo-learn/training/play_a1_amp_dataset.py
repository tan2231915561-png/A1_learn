#!/usr/bin/env python3
"""在 Isaac Lab 中并行回放 A1 AMP 专家动作数据。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--spacing", type=float, default=1.4)
parser.add_argument("--speed", type=float, default=1.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

simulation_app = AppLauncher(args).app

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext
from isaaclab_assets.robots.unitree import UNITREE_A1_CFG

from gogo_learn.dreamwaq.amp_motion import AMP_JOINT_ORDER


def main() -> int:
    manifest_path = args.dataset.resolve() / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    styles = [name for name in manifest["styles"] if manifest["styles"][name]]
    motions = []
    for style in styles:
        path = manifest_path.parent / manifest["styles"][style][0]
        data = np.load(path)
        motions.append(
            {
                "style": style,
                "joint_pos": data["joint_pos"].astype(np.float32),
                "root_height": data["root_height"].astype(np.float32),
                "lin_vel": data["base_lin_vel"].astype(np.float32),
                "ang_vel": data["base_ang_vel"].astype(np.float32),
                "root_pos": data["root_pos"].astype(np.float32) if "root_pos" in data else None,
                "root_quat": data["root_quat_xyzw"].astype(np.float32) if "root_quat_xyzw" in data else None,
            }
        )

    sim = SimulationContext(sim_utils.SimulationCfg(dt=0.02, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/GroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8))
    )

    robots: list[Articulation] = []
    origins = []
    columns = 5
    for index, motion in enumerate(motions):
        style = motion["style"]
        row, column = divmod(index, columns)
        origin = torch.tensor(
            ((column - 2) * args.spacing, (0.5 - row) * args.spacing, 0.0),
            dtype=torch.float32,
            device=args.device,
        )
        cfg = UNITREE_A1_CFG.replace(prim_path=f"/World/A1_{index}_{style}")
        # The recorded root trajectory must be free to translate and rotate.
        cfg.spawn.articulation_props.fix_root_link = False
        robots.append(Articulation(cfg))
        origins.append(origin)

    sim.set_camera_view(eye=(6.8, 7.8, 5.4), target=(0.0, 0.0, 0.25))
    sim.reset()

    joint_ids = []
    for robot in robots:
        ids, names = robot.find_joints(list(AMP_JOINT_ORDER), preserve_order=True)
        if tuple(names) != AMP_JOINT_ORDER:
            raise RuntimeError(f"AMP joint order mismatch: {names}")
        joint_ids.append(torch.tensor(ids, dtype=torch.long, device=robot.device))

    import omni.ui as ui

    velocity_labels: list[ui.Label] = []
    window = ui.Window("AMP expert telemetry", width=460, height=430)
    with window.frame:
        with ui.VStack(spacing=4):
            ui.Label("Each A1 replays one independent motion file")
            for motion in motions:
                label = ui.Label(f"{motion['style']}: waiting")
                velocity_labels.append(label)

    frame = 0.0
    print("GOGO_AMP_DATASET_GUI_READY", flush=True)
    print({"dataset": str(manifest_path.parent), "styles": styles}, flush=True)
    while simulation_app.is_running():
        for motion_index, (robot, ids, origin, motion) in enumerate(zip(robots, joint_ids, origins, motions)):
            joint_pos = motion["joint_pos"]
            root_height = motion["root_height"]
            lin_vel = motion["lin_vel"]
            ang_vel = motion["ang_vel"]
            motion_frame = int(frame) % joint_pos.shape[0]
            root_pose = robot.data.default_root_state[:, :7].clone()
            root_pose[:, :3] = origin
            if motion["root_pos"] is not None:
                root_pose[:, :3] += torch.as_tensor(motion["root_pos"][motion_frame], device=robot.device)
            else:
                root_pose[:, 2] = float(root_height[motion_frame])
            if motion["root_quat"] is not None:
                q = motion["root_quat"][motion_frame]
                root_pose[:, 3:7] = torch.tensor((q[3], q[0], q[1], q[2]), device=robot.device)
            positions = robot.data.default_joint_pos.clone()
            positions[:, ids] = torch.as_tensor(joint_pos[motion_frame], device=robot.device)
            robot.write_root_pose_to_sim(root_pose)
            robot.write_root_velocity_to_sim(torch.zeros((1, 6), device=robot.device))
            robot.write_joint_state_to_sim(positions, torch.zeros_like(positions))
            robot.write_data_to_sim()
            velocity_labels[motion_index].text = (
                f"{motion['style']:<15} "
                f"v=({lin_vel[motion_frame, 0]:+.3f}, {lin_vel[motion_frame, 1]:+.3f}, "
                f"{lin_vel[motion_frame, 2]:+.3f})  "
                f"w=({ang_vel[motion_frame, 0]:+.3f}, {ang_vel[motion_frame, 1]:+.3f}, "
                f"{ang_vel[motion_frame, 2]:+.3f})"
            )
        sim.step()
        for robot in robots:
            robot.update(0.02)
        frame += max(float(args.speed), 0.01)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
