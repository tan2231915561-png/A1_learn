#!/usr/bin/env python3
"""把 AMP for Hardware 动作重定向为当前 Isaac Lab A1 的 50 Hz 参考集。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--source",
    type=Path,
    default=Path(r"D:\NVIDIA\projects\AMP_for_hardware\datasets\mocap_motions"),
)
parser.add_argument("--output", type=Path, default=REPO_ROOT / "data/amp/a1_pace_v1")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

simulation_app = AppLauncher(args).app

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext
from isaaclab_assets.robots.unitree import UNITREE_A1_CFG

from gogo_learn.dreamwaq.amp_motion import (
    AMP_JOINT_ORDER,
    TARGET_DEFAULT_JOINT_POS,
    AMPMotion,
    convert_legacy_motion,
)


SOURCE_STYLES = {
    "pace0": ("pace", None),
    "pace1": ("pace", None),
    "trot0": ("trot", 1.0),
    "trot1": ("trot", 1.0),
    "leftturn0": ("left_turn", None),
    "rightturn0": ("right_turn", None),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_motion(path: Path, motion: AMPMotion, foot_pos_body: np.ndarray) -> None:
    np.savez_compressed(
        path,
        schema=np.array("gogo_a1_pace_amp_motion/v1"),
        name=np.array(motion.name),
        style=np.array(motion.style),
        fps=np.array(motion.fps, dtype=np.float64),
        joint_names=np.asarray(motion.joint_names),
        joint_pos=motion.joint_pos,
        joint_vel=motion.joint_vel,
        foot_pos_body=foot_pos_body,
        base_lin_vel=motion.base_lin_vel,
        base_ang_vel=motion.base_ang_vel,
        root_height=motion.root_pos[:, 2],
    )


def main() -> int:
    args.output.mkdir(parents=True, exist_ok=True)
    sim = SimulationContext(sim_utils.SimulationCfg(dt=0.002, device=args.device))
    robot_cfg = UNITREE_A1_CFG.replace(prim_path="/World/Robot")
    robot_cfg.spawn.articulation_props.fix_root_link = True
    robot = Articulation(robot_cfg)
    sim.reset()

    joint_ids_list, joint_names = robot.find_joints(list(AMP_JOINT_ORDER), preserve_order=True)
    foot_names_expected = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    foot_ids_list, foot_names = robot.find_bodies(foot_names_expected, preserve_order=True)
    if joint_names != list(AMP_JOINT_ORDER):
        raise RuntimeError(f"AMP joint order mismatch: {joint_names}")
    if foot_names != foot_names_expected:
        raise RuntimeError(f"AMP foot order mismatch: {foot_names}")
    joint_ids = torch.tensor(joint_ids_list, dtype=torch.long, device=robot.device)
    foot_ids = torch.tensor(foot_ids_list, dtype=torch.long, device=robot.device)
    hard_limits = robot.data.joint_pos_limits[0, joint_ids].detach().cpu().numpy()

    root_pose = robot.data.default_root_state[:, :7].clone()
    root_pose[:, :3] = torch.tensor((0.0, 0.0, 0.42), device=robot.device)
    root_pose[:, 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=robot.device)
    zero_velocity = torch.zeros_like(robot.data.default_joint_vel)

    def forward_kinematics(joint_pos: np.ndarray) -> np.ndarray:
        samples = []
        for frame in joint_pos:
            all_pos = robot.data.default_joint_pos.clone()
            all_pos[:, joint_ids] = torch.as_tensor(frame, dtype=all_pos.dtype, device=robot.device)
            robot.write_root_pose_to_sim(root_pose)
            robot.write_root_velocity_to_sim(torch.zeros((1, 6), device=robot.device))
            robot.write_joint_state_to_sim(all_pos, zero_velocity)
            robot.write_data_to_sim()
            sim.step()
            robot.update(0.002)
            foot_world = robot.data.body_pos_w[0, foot_ids]
            samples.append((foot_world - root_pose[0, :3]).detach().cpu().numpy())
        return np.asarray(samples, dtype=np.float64)

    styles: dict[str, list[str]] = {
        "stand": [],
        "pace": [],
        "trot": [],
        "left_turn": [],
        "right_turn": [],
    }
    records = []
    excluded = []

    stand_frames = 101
    stand = AMPMotion(
        name="stand",
        style="stand",
        fps=50.0,
        joint_names=AMP_JOINT_ORDER,
        joint_pos=np.repeat(TARGET_DEFAULT_JOINT_POS[None, :], stand_frames, axis=0),
        joint_vel=np.zeros((stand_frames, 12), dtype=np.float64),
        root_pos=np.repeat(np.array([[0.0, 0.0, 0.42]], dtype=np.float64), stand_frames, axis=0),
        root_quat_xyzw=np.repeat(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64), stand_frames, axis=0),
        base_lin_vel=np.zeros((stand_frames, 3), dtype=np.float64),
        base_ang_vel=np.zeros((stand_frames, 3), dtype=np.float64),
    )
    stand_path = args.output / "stand.npz"
    save_motion(stand_path, stand, forward_kinematics(stand.joint_pos))
    styles["stand"].append(stand_path.name)
    records.append(
        {
            "name": "stand",
            "style": "stand",
            "source": "generated_current_a1_nominal_pose",
            "output_sha256": sha256(stand_path),
            "frames": stand_frames,
            "duration_s": stand.duration_s,
            "mean_planar_speed": 0.0,
        }
    )

    for stem, (style, target_speed) in SOURCE_STYLES.items():
        source_path = args.source / f"{stem}.txt"
        motion = convert_legacy_motion(
            source_path,
            style=style,
            target_fps=50.0,
            target_planar_speed=target_speed,
        )
        below = motion.joint_pos < hard_limits[:, 0][None, :]
        above = motion.joint_pos > hard_limits[:, 1][None, :]
        if bool((below | above).any()):
            bad = np.argwhere(below | above)
            excluded.append(
                {
                    "name": stem,
                    "reason": "hard_joint_limit",
                    "first_frame": int(bad[0, 0]),
                    "joint": AMP_JOINT_ORDER[int(bad[0, 1])],
                }
            )
            continue
        output_path = args.output / f"{stem}.npz"
        foot_pos_body = forward_kinematics(motion.joint_pos)
        save_motion(output_path, motion, foot_pos_body)
        styles[style].append(output_path.name)
        records.append(
            {
                "name": stem,
                "style": style,
                "source": str(source_path.resolve()),
                "source_sha256": sha256(source_path),
                "output_sha256": sha256(output_path),
                "frames": int(motion.joint_pos.shape[0]),
                "duration_s": motion.duration_s,
                "mean_planar_speed": float(np.linalg.norm(motion.base_lin_vel[:, :2], axis=1).mean()),
                "joint_min": motion.joint_pos.min(axis=0).tolist(),
                "joint_max": motion.joint_pos.max(axis=0).tolist(),
            }
        )

    manifest = {
        "schema": "gogo_a1_pace_amp/v1",
        "fps": 50.0,
        "joint_order": list(AMP_JOINT_ORDER),
        "foot_order": foot_names_expected,
        "styles": styles,
        "omnidirectional_coverage": False,
        "motions": records,
        "excluded": excluded,
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "styles": styles, "excluded": excluded}, indent=2))
    sim.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
