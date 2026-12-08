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
    parser = argparse.ArgumentParser(description="Inspect approach-policy states at a stair policy switch threshold.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", default="Gogo-A1-Stair-Climb-v0")
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--switch_x", type=float, default=0.75)
    AppLauncher.add_app_launcher_args(parser)
    args_cli, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402

import isaaclab_ext.a1_locomotion  # noqa: F401,E402


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.observations.critic.enable_corruption = False
    env_cfg.events.base_external_force_torque = None
    env_cfg.events.push_robot = None
    reset_params = getattr(env_cfg.events.reset_base, "params", None)
    if isinstance(reset_params, dict) and "approach_probability" in reset_params:
        reset_params["approach_probability"] = 1.0
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.log_dir = str(Path(args_cli.checkpoint).resolve().parent)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    captured: list[dict[str, torch.Tensor]] = []
    captured_mask = torch.zeros(base_env.num_envs, dtype=torch.bool, device=base_env.device)

    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.max_steps):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            root_pos = robot.data.root_pos_w - base_env.scene.env_origins
            crossed = (root_pos[:, 0] >= args_cli.switch_x) & ~captured_mask
            if crossed.any():
                env_ids = crossed.nonzero(as_tuple=False).squeeze(-1)
                _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[env_ids])
                yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
                captured.append(
                    {
                        "x": root_pos[env_ids, 0].detach().cpu(),
                        "y": root_pos[env_ids, 1].detach().cpu(),
                        "z": root_pos[env_ids, 2].detach().cpu(),
                        "yaw": yaw.detach().cpu(),
                        "pitch": robot.data.projected_gravity_b[env_ids, 0].detach().cpu(),
                        "roll": robot.data.projected_gravity_b[env_ids, 1].detach().cpu(),
                        "vx": robot.data.root_lin_vel_w[env_ids, 0].detach().cpu(),
                        "vy": robot.data.root_lin_vel_w[env_ids, 1].detach().cpu(),
                        "vz": robot.data.root_lin_vel_w[env_ids, 2].detach().cpu(),
                        "wx": robot.data.root_ang_vel_w[env_ids, 0].detach().cpu(),
                        "wy": robot.data.root_ang_vel_w[env_ids, 1].detach().cpu(),
                        "wz": robot.data.root_ang_vel_w[env_ids, 2].detach().cpu(),
                        "step": base_env.episode_length_buf[env_ids].float().detach().cpu(),
                    }
                )
                captured_mask |= crossed

            done_mask = dones.to(torch.bool)
            if done_mask.any():
                captured_mask[done_mask] = False
            if sum(entry["x"].numel() for entry in captured) >= args_cli.samples:
                break

    total = sum(entry["x"].numel() for entry in captured)
    print(f"samples={total}")
    if captured:
        values = {key: torch.cat([entry[key] for entry in captured])[: args_cli.samples] for key in captured[0]}
        for key, tensor in values.items():
            abs_tensor = tensor.abs() if key in {"yaw", "pitch", "roll"} else tensor
            print(
                f"{key}_mean={tensor.mean().item():.4f} "
                f"{key}_std={tensor.std(unbiased=False).item():.4f} "
                f"{key}_min={tensor.min().item():.4f} "
                f"{key}_p05={torch.quantile(tensor, 0.05).item():.4f} "
                f"{key}_p50={torch.quantile(tensor, 0.50).item():.4f} "
                f"{key}_p95={torch.quantile(tensor, 0.95).item():.4f} "
                f"{key}_max={tensor.max().item():.4f}"
            )
            if key in {"yaw", "pitch", "roll"}:
                print(
                    f"abs_{key}_mean={abs_tensor.mean().item():.4f} "
                    f"abs_{key}_p95={torch.quantile(abs_tensor, 0.95).item():.4f} "
                    f"abs_{key}_max={abs_tensor.max().item():.4f}"
                )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
