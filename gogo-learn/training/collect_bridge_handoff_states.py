#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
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
    parser = argparse.ArgumentParser(description="Collect real flat-to-bridge handoff states for stair finisher resets.")
    parser.add_argument("--flat_checkpoint", required=True)
    parser.add_argument("--bridge_checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", default="Gogo-A1-Stair-Climb-Switch-X070-Edge-X068-v0")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--max_steps", type=int, default=900)
    parser.add_argument("--stage1_x", type=float, default=0.58)
    parser.add_argument("--capture_x", type=float, default=0.68)
    parser.add_argument("--max_capture_x", type=float, default=0.74)
    parser.add_argument("--flat_cmd_x", type=float, default=0.25)
    parser.add_argument("--max_abs_y", type=float, default=0.16)
    parser.add_argument("--max_abs_yaw", type=float, default=0.35)
    parser.add_argument("--max_abs_pitch", type=float, default=0.45)
    parser.add_argument("--max_abs_roll", type=float, default=0.28)
    parser.add_argument("--min_z", type=float, default=0.245)
    parser.add_argument("--max_z", type=float, default=0.42)
    parser.add_argument("--min_vx", type=float, default=-0.08)
    parser.add_argument("--max_vx", type=float, default=0.32)
    parser.add_argument("--max_abs_vy", type=float, default=0.16)
    parser.add_argument("--max_abs_wz", type=float, default=1.40)
    AppLauncher.add_app_launcher_args(parser)
    args_cli, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402

import isaaclab_ext.a1_locomotion  # noqa: F401,E402
from isaaclab_ext.a1_locomotion import mdp as gogo_mdp  # noqa: E402
from isaaclab_ext.a1_locomotion.env_cfg import STAIR_FIRST_RISER_X, STAIR_STEP_HEIGHT_RANGE  # noqa: E402


def load_flat_actor(path: str, device: str) -> nn.Sequential:
    state = torch.load(path, weights_only=False, map_location=device)["model_state_dict"]
    actor = nn.Sequential(
        nn.Linear(47, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 12),
    ).to(device)
    actor_state = {key.removeprefix("actor."): value for key, value in state.items() if key.startswith("actor.")}
    actor.load_state_dict(actor_state)
    actor.eval()
    return actor


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.observations.critic.enable_corruption = False
    env_cfg.events.base_external_force_torque = None
    env_cfg.events.push_robot = None
    env_cfg.events.reset_base.func = gogo_mdp.reset_stair_climb_root_state
    env_cfg.events.reset_base.params = {
        "first_riser_x": STAIR_FIRST_RISER_X,
        "step_height_range": STAIR_STEP_HEIGHT_RANGE,
        "approach_probability": 1.0,
        "approach_x_range": (-0.20, 0.18),
        "near_step_x_range": (0.58, 0.88),
        "y_range": (-0.05, 0.05),
        "yaw_range": (-0.08, 0.08),
        "base_height": 0.31,
        "step_base_clearance": 0.29,
        "velocity_range": {
            "x": (0.0, 0.05),
            "y": (-0.02, 0.02),
            "z": (-0.02, 0.02),
            "roll": (0.0, 0.0),
            "pitch": (-0.04, 0.04),
            "yaw": (-0.05, 0.05),
        },
        "joint_position_scale_range": (0.98, 1.02),
        "joint_velocity_range": (-0.05, 0.05),
    }
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.log_dir = str(Path(args_cli.output).resolve().parent)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base_env = env.unwrapped
    device = base_env.device
    robot = base_env.scene["robot"]
    flat_actor = load_flat_actor(args_cli.flat_checkpoint, device)
    bridge_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    bridge_runner.load(args_cli.bridge_checkpoint)
    bridge_policy = bridge_runner.get_inference_policy(device=device)

    flat_last_action = torch.zeros((base_env.num_envs, 12), dtype=torch.float32, device=device)
    stage = torch.zeros(base_env.num_envs, dtype=torch.long, device=device)
    captured_mask = torch.zeros(base_env.num_envs, dtype=torch.bool, device=device)
    chunks: dict[str, list[torch.Tensor]] = {
        "root_pos_local": [],
        "root_quat_w": [],
        "root_vel_w": [],
        "joint_pos": [],
        "joint_vel": [],
        "last_action": [],
        "episode_step": [],
        "yaw": [],
        "projected_gravity": [],
    }

    def flat_policy_actions() -> torch.Tensor:
        command = torch.zeros((base_env.num_envs, 3), dtype=torch.float32, device=device)
        command[:, 0] = args_cli.flat_cmd_x
        phase = torch.remainder(base_env.episode_length_buf.to(torch.float32) * base_env.step_dt * 1.6, 1.0)
        angle = 2.0 * math.pi * phase
        gait_phase = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)
        flat_obs = torch.cat(
            (
                robot.data.projected_gravity_b,
                robot.data.root_ang_vel_b,
                robot.data.joint_pos - robot.data.default_joint_pos,
                robot.data.joint_vel - robot.data.default_joint_vel,
                flat_last_action,
                command,
                gait_phase,
            ),
            dim=1,
        )
        return flat_actor(flat_obs)

    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.max_steps):
            root_pos_local = robot.data.root_pos_w - base_env.scene.env_origins
            stage = torch.where((stage == 0) & (root_pos_local[:, 0] >= args_cli.stage1_x), torch.ones_like(stage), stage)
            flat_actions = flat_policy_actions()
            bridge_actions = bridge_policy(obs)
            actions = torch.where(stage.unsqueeze(1) == 0, flat_actions, bridge_actions)
            flat_last_action = actions.detach()
            obs, _, dones, _ = env.step(actions)

            root_pos_local = robot.data.root_pos_w - base_env.scene.env_origins
            reached = (
                (stage == 1)
                & (root_pos_local[:, 0] >= args_cli.capture_x)
                & (root_pos_local[:, 0] <= args_cli.max_capture_x)
                & ~captured_mask
            )
            if reached.any():
                env_ids = reached.nonzero(as_tuple=False).squeeze(-1)
                _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[env_ids])
                yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
                keep = (
                    (torch.abs(root_pos_local[env_ids, 1]) <= args_cli.max_abs_y)
                    & (torch.abs(yaw) <= args_cli.max_abs_yaw)
                    & (torch.abs(robot.data.projected_gravity_b[env_ids, 0]) <= args_cli.max_abs_pitch)
                    & (torch.abs(robot.data.projected_gravity_b[env_ids, 1]) <= args_cli.max_abs_roll)
                    & (root_pos_local[env_ids, 2] >= args_cli.min_z)
                    & (root_pos_local[env_ids, 2] <= args_cli.max_z)
                    & (robot.data.root_vel_w[env_ids, 0] >= args_cli.min_vx)
                    & (robot.data.root_vel_w[env_ids, 0] <= args_cli.max_vx)
                    & (torch.abs(robot.data.root_vel_w[env_ids, 1]) <= args_cli.max_abs_vy)
                    & (torch.abs(robot.data.root_vel_w[env_ids, 5]) <= args_cli.max_abs_wz)
                )
                env_ids = env_ids[keep]
                yaw = yaw[keep]
                if env_ids.numel() > 0:
                    captured_mask[env_ids] = True
                    chunks["root_pos_local"].append(root_pos_local[env_ids].detach().cpu())
                    chunks["root_quat_w"].append(robot.data.root_quat_w[env_ids].detach().cpu())
                    chunks["root_vel_w"].append(robot.data.root_vel_w[env_ids].detach().cpu())
                    chunks["joint_pos"].append(robot.data.joint_pos[env_ids].detach().cpu())
                    chunks["joint_vel"].append(robot.data.joint_vel[env_ids].detach().cpu())
                    chunks["last_action"].append(flat_last_action[env_ids].detach().cpu())
                    chunks["episode_step"].append(base_env.episode_length_buf[env_ids].detach().cpu())
                    chunks["yaw"].append(yaw.detach().cpu())
                    chunks["projected_gravity"].append(robot.data.projected_gravity_b[env_ids].detach().cpu())

            done_mask = dones.to(torch.bool)
            if done_mask.any():
                stage[done_mask] = 0
                captured_mask[done_mask] = False
                flat_last_action[done_mask] = 0.0

            if sum(part.shape[0] for part in chunks["root_pos_local"]) >= args_cli.samples:
                break

    total = sum(part.shape[0] for part in chunks["root_pos_local"])
    if total == 0:
        raise RuntimeError("No bridge handoff states were collected.")
    dataset = {key: torch.cat(value, dim=0)[: args_cli.samples] for key, value in chunks.items()}
    output = Path(args_cli.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output)
    print(f"saved={output}")
    print(f"samples={dataset['root_pos_local'].shape[0]}")

    stats = {
        "x": dataset["root_pos_local"][:, 0],
        "y": dataset["root_pos_local"][:, 1],
        "z": dataset["root_pos_local"][:, 2],
        "yaw": dataset["yaw"],
        "pitch": dataset["projected_gravity"][:, 0],
        "roll": dataset["projected_gravity"][:, 1],
        "vx": dataset["root_vel_w"][:, 0],
        "vy": dataset["root_vel_w"][:, 1],
        "vz": dataset["root_vel_w"][:, 2],
        "wx": dataset["root_vel_w"][:, 3],
        "wy": dataset["root_vel_w"][:, 4],
        "wz": dataset["root_vel_w"][:, 5],
        "step": dataset["episode_step"].to(torch.float32),
    }
    for key, tensor in stats.items():
        print(
            f"{key}_mean={tensor.mean().item():.4f} "
            f"{key}_std={tensor.std(unbiased=False).item():.4f} "
            f"{key}_p05={torch.quantile(tensor, 0.05).item():.4f} "
            f"{key}_p50={torch.quantile(tensor, 0.50).item():.4f} "
            f"{key}_p95={torch.quantile(tensor, 0.95).item():.4f}"
        )
        if key in {"yaw", "pitch", "roll"}:
            abs_tensor = tensor.abs()
            print(
                f"abs_{key}_mean={abs_tensor.mean().item():.4f} "
                f"abs_{key}_p95={torch.quantile(abs_tensor, 0.95).item():.4f} "
                f"abs_{key}_max={abs_tensor.max().item():.4f}"
            )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
