#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

from isaaclab.app import AppLauncher  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect initial reset poses for an A1 stair task.")
    parser.add_argument("--task", default="Gogo-A1-Stair-Climb-FlatStart-X058-RearStrict-X068-v0")
    parser.add_argument("--num_envs", type=int, default=64)
    AppLauncher.add_app_launcher_args(parser)
    args_cli, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import isaaclab_ext.a1_locomotion  # noqa: F401,E402
from isaaclab_ext.a1_locomotion import mdp as gogo_mdp  # noqa: E402
from isaaclab_ext.a1_locomotion.env_cfg import STAIR_FIRST_RISER_X, STAIR_STEP_HEIGHT_RANGE  # noqa: E402


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.observations.critic.enable_corruption = False
    env_cfg.events.base_external_force_torque = None
    env_cfg.events.push_robot = None
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    foot_body_ids, _ = robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
    root_pos = robot.data.root_pos_w - base_env.scene.env_origins
    foot_pos = robot.data.body_pos_w[:, foot_body_ids, :] - base_env.scene.env_origins.unsqueeze(1)
    _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    gravity_xy = torch.abs(robot.data.projected_gravity_b[:, :2])
    step_height = gogo_mdp._terrain_level_step_height(base_env, STAIR_STEP_HEIGHT_RANGE)
    foot_on_step = (foot_pos[:, :, 0] >= STAIR_FIRST_RISER_X) & (
        foot_pos[:, :, 2] >= step_height.unsqueeze(1) - 0.010
    )

    print(f"task={args_cli.task}")
    print(f"first_riser_x={STAIR_FIRST_RISER_X:.3f}")
    print(
        "root_x "
        f"min={root_pos[:, 0].min().item():.3f} "
        f"mean={root_pos[:, 0].mean().item():.3f} "
        f"max={root_pos[:, 0].max().item():.3f}"
    )
    print(
        "root_y_abs "
        f"mean={torch.abs(root_pos[:, 1]).mean().item():.3f} "
        f"max={torch.abs(root_pos[:, 1]).max().item():.3f}"
    )
    print(
        "root_z "
        f"min={root_pos[:, 2].min().item():.3f} "
        f"mean={root_pos[:, 2].mean().item():.3f} "
        f"max={root_pos[:, 2].max().item():.3f}"
    )
    print(
        "step_height "
        f"min={step_height.min().item():.3f} "
        f"mean={step_height.mean().item():.3f} "
        f"max={step_height.max().item():.3f}"
    )
    print(
        "pose "
        f"abs_yaw_mean={torch.abs(yaw).mean().item():.4f} "
        f"abs_yaw_max={torch.abs(yaw).max().item():.4f} "
        f"pitch_proj_mean={gravity_xy[:, 0].mean().item():.4f} "
        f"pitch_proj_max={gravity_xy[:, 0].max().item():.4f} "
        f"roll_proj_mean={gravity_xy[:, 1].mean().item():.4f} "
        f"roll_proj_max={gravity_xy[:, 1].max().item():.4f}"
    )
    print(f"starts_before_riser={(root_pos[:, 0] < STAIR_FIRST_RISER_X).float().mean().item():.3f}")
    print(f"minimum_riser_gap={(STAIR_FIRST_RISER_X - root_pos[:, 0].max()).item():.3f}")
    print(
        "front_foot_x "
        f"min={foot_pos[:, :2, 0].min().item():.3f} "
        f"mean={foot_pos[:, :2, 0].mean().item():.3f} "
        f"max={foot_pos[:, :2, 0].max().item():.3f}"
    )
    print(
        "rear_foot_x "
        f"min={foot_pos[:, 2:, 0].min().item():.3f} "
        f"mean={foot_pos[:, 2:, 0].mean().item():.3f} "
        f"max={foot_pos[:, 2:, 0].max().item():.3f}"
    )
    print(
        "foot_z "
        f"min={foot_pos[:, :, 2].min().item():.3f} "
        f"mean={foot_pos[:, :, 2].mean().item():.3f} "
        f"max={foot_pos[:, :, 2].max().item():.3f}"
    )
    print(f"any_foot_on_step_rate={torch.any(foot_on_step, dim=1).float().mean().item():.3f}")
    print(f"front_foot_on_step_rate={torch.any(foot_on_step[:, :2], dim=1).float().mean().item():.3f}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
