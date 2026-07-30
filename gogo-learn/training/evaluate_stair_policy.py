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
    parser = argparse.ArgumentParser(description="Evaluate a Gogo A1 stair policy on the fixed training terrain.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", default="Gogo-A1-Stair-Climb-v0")
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--max_steps", type=int, default=1200)
    parser.add_argument("--approach_only", action="store_true")
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--approach_probability", type=float, default=None)
    parser.add_argument("--switch_probability", type=float, default=None)
    parser.add_argument("--cmd_x", type=float, default=None)
    parser.add_argument("--cmd_y", type=float, default=0.0)
    parser.add_argument("--cmd_yaw", type=float, default=0.0)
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
from isaaclab_ext.a1_locomotion import mdp as gogo_mdp  # noqa: E402
from isaaclab_ext.a1_locomotion.env_cfg import STAIR_FIRST_RISER_X, STAIR_STEP_HEIGHT_RANGE  # noqa: E402


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.observations.critic.enable_corruption = False
    env_cfg.events.base_external_force_torque = None
    env_cfg.events.push_robot = None
    if args_cli.approach_only:
        reset_params = getattr(env_cfg.events.reset_base, "params", None)
        if isinstance(reset_params, dict) and "approach_probability" in reset_params:
            reset_params["approach_probability"] = 1.0
            if "switch_probability" in reset_params:
                reset_params["switch_probability"] = 0.0
    if args_cli.approach_probability is not None:
        reset_params = getattr(env_cfg.events.reset_base, "params", None)
        if isinstance(reset_params, dict) and "approach_probability" in reset_params:
            reset_params["approach_probability"] = args_cli.approach_probability
    if args_cli.switch_probability is not None:
        reset_params = getattr(env_cfg.events.reset_base, "params", None)
        if isinstance(reset_params, dict) and "switch_probability" in reset_params:
            reset_params["switch_probability"] = args_cli.switch_probability
    if args_cli.dataset_path is not None:
        reset_params = getattr(env_cfg.events.reset_base, "params", None)
        if isinstance(reset_params, dict) and "dataset_path" in reset_params:
            reset_params["dataset_path"] = args_cli.dataset_path
    if args_cli.cmd_x is not None:
        env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.cmd_x, args_cli.cmd_x)
        env_cfg.commands.base_velocity.ranges.lin_vel_y = (args_cli.cmd_y, args_cli.cmd_y)
        env_cfg.commands.base_velocity.ranges.ang_vel_z = (args_cli.cmd_yaw, args_cli.cmd_yaw)
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.log_dir = str(Path(args_cli.checkpoint).resolve().parent)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    front_foot_body_ids, _ = robot.find_bodies(["FL_foot", "FR_foot"], preserve_order=True)
    rear_foot_body_ids, _ = robot.find_bodies(["RL_foot", "RR_foot"], preserve_order=True)
    contact_sensor = base_env.scene.sensors["contact_forces"]
    front_contact_body_ids, _ = contact_sensor.find_bodies(["FL_foot", "FR_foot"], preserve_order=True)
    rear_contact_body_ids, _ = contact_sensor.find_bodies(["RL_foot", "RR_foot"], preserve_order=True)
    completed = 0
    success_count = 0
    fall_count = 0
    bad_yaw_count = 0
    trunk_contact_count = 0
    low_base_count = 0
    timeout_count = 0
    success_steps: list[torch.Tensor] = []
    fall_steps: list[torch.Tensor] = []
    captured_done: list[dict[str, torch.Tensor]] = []
    max_pitch_sum = 0.0
    max_roll_sum = 0.0
    sampled_steps = 0
    episode_max_x = torch.full((base_env.num_envs,), -1.0e9, dtype=torch.float32, device=base_env.device)
    episode_max_z = torch.full((base_env.num_envs,), -1.0e9, dtype=torch.float32, device=base_env.device)
    episode_x_at_max_z = torch.zeros(base_env.num_envs, dtype=torch.float32, device=base_env.device)
    episode_y_at_max_z = torch.zeros(base_env.num_envs, dtype=torch.float32, device=base_env.device)
    episode_yaw_at_max_z = torch.zeros(base_env.num_envs, dtype=torch.float32, device=base_env.device)
    episode_max_z_after_x064 = torch.full((base_env.num_envs,), -1.0e9, dtype=torch.float32, device=base_env.device)
    episode_max_z_after_x072 = torch.full((base_env.num_envs,), -1.0e9, dtype=torch.float32, device=base_env.device)
    episode_max_x_at_z030 = torch.full((base_env.num_envs,), -1.0e9, dtype=torch.float32, device=base_env.device)
    episode_max_x_at_z032 = torch.full((base_env.num_envs,), -1.0e9, dtype=torch.float32, device=base_env.device)
    episode_max_x_at_z034 = torch.full((base_env.num_envs,), -1.0e9, dtype=torch.float32, device=base_env.device)

    original_reset_idx = base_env._reset_idx
    evaluation_started = False

    def get_termination_term(name: str) -> torch.Tensor:
        try:
            return base_env.termination_manager.get_term(name)
        except (KeyError, ValueError):
            return torch.zeros(base_env.num_envs, dtype=torch.bool, device=base_env.device)

    def _update_episode_extrema(env_ids_tensor: torch.Tensor | None = None) -> None:
        if env_ids_tensor is None:
            env_ids_tensor = torch.arange(base_env.num_envs, dtype=torch.long, device=base_env.device)
        if env_ids_tensor.numel() == 0:
            return
        root_pos = robot.data.root_pos_w[env_ids_tensor] - base_env.scene.env_origins[env_ids_tensor]
        _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[env_ids_tensor])
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))

        episode_max_x[env_ids_tensor] = torch.maximum(episode_max_x[env_ids_tensor], root_pos[:, 0])
        higher = root_pos[:, 2] > episode_max_z[env_ids_tensor]
        if higher.any():
            high_ids = env_ids_tensor[higher]
            episode_max_z[high_ids] = root_pos[higher, 2]
            episode_x_at_max_z[high_ids] = root_pos[higher, 0]
            episode_y_at_max_z[high_ids] = root_pos[higher, 1]
            episode_yaw_at_max_z[high_ids] = torch.abs(yaw[higher])

        after_x064 = root_pos[:, 0] >= 0.64
        if after_x064.any():
            ids = env_ids_tensor[after_x064]
            episode_max_z_after_x064[ids] = torch.maximum(episode_max_z_after_x064[ids], root_pos[after_x064, 2])
        after_x072 = root_pos[:, 0] >= 0.72
        if after_x072.any():
            ids = env_ids_tensor[after_x072]
            episode_max_z_after_x072[ids] = torch.maximum(episode_max_z_after_x072[ids], root_pos[after_x072, 2])
        high_z030 = root_pos[:, 2] >= 0.30
        if high_z030.any():
            ids = env_ids_tensor[high_z030]
            episode_max_x_at_z030[ids] = torch.maximum(episode_max_x_at_z030[ids], root_pos[high_z030, 0])
        high_z032 = root_pos[:, 2] >= 0.32
        if high_z032.any():
            ids = env_ids_tensor[high_z032]
            episode_max_x_at_z032[ids] = torch.maximum(episode_max_x_at_z032[ids], root_pos[high_z032, 0])
        high_z034 = root_pos[:, 2] >= 0.34
        if high_z034.any():
            ids = env_ids_tensor[high_z034]
            episode_max_x_at_z034[ids] = torch.maximum(episode_max_x_at_z034[ids], root_pos[high_z034, 0])

    def _reset_episode_extrema(env_ids_tensor: torch.Tensor | None = None) -> None:
        if env_ids_tensor is None:
            env_ids_tensor = torch.arange(base_env.num_envs, dtype=torch.long, device=base_env.device)
        if env_ids_tensor.numel() == 0:
            return
        root_pos = robot.data.root_pos_w[env_ids_tensor] - base_env.scene.env_origins[env_ids_tensor]
        _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[env_ids_tensor])
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))

        episode_max_x[env_ids_tensor] = root_pos[:, 0]
        episode_max_z[env_ids_tensor] = root_pos[:, 2]
        episode_x_at_max_z[env_ids_tensor] = root_pos[:, 0]
        episode_y_at_max_z[env_ids_tensor] = root_pos[:, 1]
        episode_yaw_at_max_z[env_ids_tensor] = torch.abs(yaw)
        episode_max_z_after_x064[env_ids_tensor] = torch.where(
            root_pos[:, 0] >= 0.64, root_pos[:, 2], torch.full_like(root_pos[:, 2], -1.0e9)
        )
        episode_max_z_after_x072[env_ids_tensor] = torch.where(
            root_pos[:, 0] >= 0.72, root_pos[:, 2], torch.full_like(root_pos[:, 2], -1.0e9)
        )
        episode_max_x_at_z030[env_ids_tensor] = torch.where(
            root_pos[:, 2] >= 0.30, root_pos[:, 0], torch.full_like(root_pos[:, 0], -1.0e9)
        )
        episode_max_x_at_z032[env_ids_tensor] = torch.where(
            root_pos[:, 2] >= 0.32, root_pos[:, 0], torch.full_like(root_pos[:, 0], -1.0e9)
        )
        episode_max_x_at_z034[env_ids_tensor] = torch.where(
            root_pos[:, 2] >= 0.34, root_pos[:, 0], torch.full_like(root_pos[:, 0], -1.0e9)
        )

    def capture_then_reset(env_ids):
        env_ids_tensor = torch.as_tensor(env_ids, device=base_env.device, dtype=torch.long)
        if env_ids_tensor.numel() > 0 and evaluation_started:
            root_pos = robot.data.root_pos_w[env_ids_tensor] - base_env.scene.env_origins[env_ids_tensor]
            _update_episode_extrema(env_ids_tensor)
            rear_foot_pos = (
                robot.data.body_pos_w[env_ids_tensor][:, rear_foot_body_ids, :]
                - base_env.scene.env_origins[env_ids_tensor].unsqueeze(1)
            )
            front_foot_pos = (
                robot.data.body_pos_w[env_ids_tensor][:, front_foot_body_ids, :]
                - base_env.scene.env_origins[env_ids_tensor].unsqueeze(1)
            )
            front_forces = contact_sensor.data.net_forces_w_history[env_ids_tensor][:, :, front_contact_body_ids, :]
            front_contacts = torch.max(torch.linalg.norm(front_forces, dim=-1), dim=1)[0] > 0.5
            rear_forces = contact_sensor.data.net_forces_w_history[env_ids_tensor][:, :, rear_contact_body_ids, :]
            rear_contacts = torch.max(torch.linalg.norm(rear_forces, dim=-1), dim=1)[0] > 0.5
            step_height = gogo_mdp._terrain_level_step_height(base_env, STAIR_STEP_HEIGHT_RANGE)[env_ids_tensor]
            front_x_ok = front_foot_pos[:, :, 0] >= STAIR_FIRST_RISER_X - 0.030
            front_z_ok = (front_foot_pos[:, :, 2] >= step_height.unsqueeze(1) - 0.012) & (
                front_foot_pos[:, :, 2] <= step_height.unsqueeze(1) + 0.150
            )
            front_y_ok = torch.abs(front_foot_pos[:, :, 1]) <= 0.32
            rear_x_ok = rear_foot_pos[:, :, 0] >= STAIR_FIRST_RISER_X - 0.025
            rear_z_ok = (rear_foot_pos[:, :, 2] >= step_height.unsqueeze(1) - 0.010) & (
                rear_foot_pos[:, :, 2] <= step_height.unsqueeze(1) + 0.125
            )
            rear_y_ok = torch.abs(rear_foot_pos[:, :, 1]) <= 0.34
            gravity_xy = torch.abs(robot.data.projected_gravity_b[env_ids_tensor, :2])
            _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[env_ids_tensor])
            yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
            captured_done.append(
                {
                    "env_ids": env_ids_tensor.detach().cpu(),
                    "x": root_pos[:, 0].float().detach().cpu(),
                    "y": root_pos[:, 1].float().detach().cpu(),
                    "z": root_pos[:, 2].float().detach().cpu(),
                    "pitch": gravity_xy[:, 0].float().detach().cpu(),
                    "roll": gravity_xy[:, 1].float().detach().cpu(),
                    "yaw": torch.abs(yaw).float().detach().cpu(),
                    "max_x": episode_max_x[env_ids_tensor].float().detach().cpu(),
                    "max_z": episode_max_z[env_ids_tensor].float().detach().cpu(),
                    "x_at_max_z": episode_x_at_max_z[env_ids_tensor].float().detach().cpu(),
                    "y_at_max_z": episode_y_at_max_z[env_ids_tensor].float().detach().cpu(),
                    "yaw_at_max_z": episode_yaw_at_max_z[env_ids_tensor].float().detach().cpu(),
                    "max_z_after_x064": episode_max_z_after_x064[env_ids_tensor].float().detach().cpu(),
                    "max_z_after_x072": episode_max_z_after_x072[env_ids_tensor].float().detach().cpu(),
                    "max_x_at_z030": episode_max_x_at_z030[env_ids_tensor].float().detach().cpu(),
                    "max_x_at_z032": episode_max_x_at_z032[env_ids_tensor].float().detach().cpu(),
                    "max_x_at_z034": episode_max_x_at_z034[env_ids_tensor].float().detach().cpu(),
                    "front_mean_x": front_foot_pos[:, :, 0].mean(dim=1).float().detach().cpu(),
                    "front_min_x": front_foot_pos[:, :, 0].min(dim=1).values.float().detach().cpu(),
                    "front_mean_z": front_foot_pos[:, :, 2].mean(dim=1).float().detach().cpu(),
                    "front_contact_count": front_contacts.sum(dim=1).float().detach().cpu(),
                    "front_pose_on_step_any": torch.any(front_x_ok & front_z_ok & front_y_ok, dim=1).detach().cpu(),
                    "front_pose_contact_on_step_any": torch.any(
                        front_x_ok & front_z_ok & front_y_ok & front_contacts, dim=1
                    ).detach().cpu(),
                    "rear_mean_x": rear_foot_pos[:, :, 0].mean(dim=1).float().detach().cpu(),
                    "rear_min_x": rear_foot_pos[:, :, 0].min(dim=1).values.float().detach().cpu(),
                    "rear_mean_z": rear_foot_pos[:, :, 2].mean(dim=1).float().detach().cpu(),
                    "rear_contact_count": rear_contacts.sum(dim=1).float().detach().cpu(),
                    "rear_pose_on_step": torch.all(rear_x_ok & rear_z_ok & rear_y_ok, dim=1).detach().cpu(),
                    "success": get_termination_term("success")[env_ids_tensor].detach().cpu(),
                    "fall": get_termination_term("fall")[env_ids_tensor].detach().cpu(),
                    "bad_yaw": get_termination_term("bad_yaw")[env_ids_tensor].detach().cpu(),
                    "trunk_contact": get_termination_term("trunk_contact")[env_ids_tensor].detach().cpu(),
                    "low_base_at_riser": get_termination_term("low_base_at_riser")[env_ids_tensor].detach().cpu(),
                    "time_out": get_termination_term("time_out")[env_ids_tensor].detach().cpu(),
                    "steps": base_env.episode_length_buf[env_ids_tensor].float().detach().cpu(),
                }
            )
        result = original_reset_idx(env_ids)
        if env_ids_tensor.numel() > 0:
            _reset_episode_extrema(env_ids_tensor)
        return result

    base_env._reset_idx = capture_then_reset

    obs = env.get_observations()
    _reset_episode_extrema()
    evaluation_started = True
    with torch.inference_mode():
        for _ in range(args_cli.max_steps):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            _update_episode_extrema()
            success = get_termination_term("success")
            fall = get_termination_term("fall")
            time_out = get_termination_term("time_out")
            bad_yaw = get_termination_term("bad_yaw")
            trunk_contact = get_termination_term("trunk_contact")
            low_base_at_riser = get_termination_term("low_base_at_riser")

            gravity_xy = torch.abs(robot.data.projected_gravity_b[:, :2])
            max_pitch_sum += float(gravity_xy[:, 0].mean().cpu())
            max_roll_sum += float(gravity_xy[:, 1].mean().cpu())
            sampled_steps += 1

            done_mask = dones.to(torch.bool)
            done_count = int(done_mask.sum().cpu())
            if done_count:
                success_count += int(success[done_mask].sum().cpu())
                fall_count += int(fall[done_mask].sum().cpu())
                bad_yaw_count += int(bad_yaw[done_mask].sum().cpu())
                trunk_contact_count += int(trunk_contact[done_mask].sum().cpu())
                low_base_count += int(low_base_at_riser[done_mask].sum().cpu())
                timeout_count += int(time_out[done_mask].sum().cpu())
                success_steps.append(base_env.episode_length_buf[done_mask & success].float().detach().cpu())
                fall_steps.append(base_env.episode_length_buf[done_mask & fall].float().detach().cpu())
                completed += done_count
                if completed >= args_cli.episodes:
                    break

    total = max(completed, 1)
    success_step_values = torch.cat(success_steps) if success_steps else torch.empty(0)
    fall_step_values = torch.cat(fall_steps) if fall_steps else torch.empty(0)
    print(f"completed_episodes={completed}")
    print(f"success_rate={success_count / total:.4f} success_count={success_count}")
    print(f"fall_rate={fall_count / total:.4f} fall_count={fall_count}")
    print(f"bad_yaw_rate={bad_yaw_count / total:.4f} bad_yaw_count={bad_yaw_count}")
    print(f"trunk_contact_rate={trunk_contact_count / total:.4f} trunk_contact_count={trunk_contact_count}")
    print(f"low_base_rate={low_base_count / total:.4f} low_base_count={low_base_count}")
    print(f"timeout_rate={timeout_count / total:.4f} timeout_count={timeout_count}")
    if success_step_values.numel() > 0:
        print(f"mean_success_step={success_step_values.mean().item():.1f}")
    if fall_step_values.numel() > 0:
        print(f"mean_fall_step={fall_step_values.mean().item():.1f}")
    if captured_done:
        done_x_values = torch.cat([entry["x"] for entry in captured_done])
        done_y_values = torch.cat([entry["y"] for entry in captured_done])
        done_z_values = torch.cat([entry["z"] for entry in captured_done])
        done_pitch_values = torch.cat([entry["pitch"] for entry in captured_done])
        done_roll_values = torch.cat([entry["roll"] for entry in captured_done])
        done_yaw_values = torch.cat([entry["yaw"] for entry in captured_done])
        done_max_x_values = torch.cat([entry["max_x"] for entry in captured_done])
        done_max_z_values = torch.cat([entry["max_z"] for entry in captured_done])
        done_x_at_max_z_values = torch.cat([entry["x_at_max_z"] for entry in captured_done])
        done_y_at_max_z_values = torch.cat([entry["y_at_max_z"] for entry in captured_done])
        done_yaw_at_max_z_values = torch.cat([entry["yaw_at_max_z"] for entry in captured_done])
        done_max_z_after_x064_values = torch.cat([entry["max_z_after_x064"] for entry in captured_done])
        done_max_z_after_x072_values = torch.cat([entry["max_z_after_x072"] for entry in captured_done])
        done_max_x_at_z030_values = torch.cat([entry["max_x_at_z030"] for entry in captured_done])
        done_max_x_at_z032_values = torch.cat([entry["max_x_at_z032"] for entry in captured_done])
        done_max_x_at_z034_values = torch.cat([entry["max_x_at_z034"] for entry in captured_done])
        done_front_mean_x_values = torch.cat([entry["front_mean_x"] for entry in captured_done])
        done_front_min_x_values = torch.cat([entry["front_min_x"] for entry in captured_done])
        done_front_mean_z_values = torch.cat([entry["front_mean_z"] for entry in captured_done])
        done_front_contact_count_values = torch.cat([entry["front_contact_count"] for entry in captured_done])
        done_front_pose_on_step_any_values = torch.cat(
            [entry["front_pose_on_step_any"] for entry in captured_done]
        ).to(torch.bool)
        done_front_pose_contact_on_step_any_values = torch.cat(
            [entry["front_pose_contact_on_step_any"] for entry in captured_done]
        ).to(torch.bool)
        done_rear_mean_x_values = torch.cat([entry["rear_mean_x"] for entry in captured_done])
        done_rear_min_x_values = torch.cat([entry["rear_min_x"] for entry in captured_done])
        done_rear_mean_z_values = torch.cat([entry["rear_mean_z"] for entry in captured_done])
        done_rear_contact_count_values = torch.cat([entry["rear_contact_count"] for entry in captured_done])
        done_rear_pose_on_step_values = torch.cat([entry["rear_pose_on_step"] for entry in captured_done]).to(torch.bool)
        done_steps_values = torch.cat([entry["steps"] for entry in captured_done])
        done_success_values = torch.cat([entry["success"] for entry in captured_done]).to(torch.bool)
        done_fall_values = torch.cat([entry["fall"] for entry in captured_done]).to(torch.bool)
        done_bad_yaw_values = torch.cat([entry["bad_yaw"] for entry in captured_done]).to(torch.bool)
        done_trunk_contact_values = torch.cat([entry["trunk_contact"] for entry in captured_done]).to(torch.bool)
        done_low_base_values = torch.cat([entry["low_base_at_riser"] for entry in captured_done]).to(torch.bool)
        timeout_values = torch.cat([entry["time_out"] for entry in captured_done]).to(torch.bool)
        print(f"mean_done_x={done_x_values.mean().item():.3f}")
        print(f"mean_done_y={done_y_values.mean().item():.3f}")
        print(f"mean_done_abs_y={done_y_values.abs().mean().item():.3f}")
        print(f"p95_done_abs_y={torch.quantile(done_y_values.abs(), 0.95).item():.3f}")
        print(f"mean_done_z={done_z_values.mean().item():.3f}")
        print(f"mean_done_max_x={done_max_x_values.mean().item():.3f}")
        print(f"mean_done_max_z={done_max_z_values.mean().item():.3f}")
        print(f"p95_done_max_z={torch.quantile(done_max_z_values, 0.95).item():.3f}")
        print(f"mean_done_x_at_max_z={done_x_at_max_z_values.mean().item():.3f}")
        print(f"mean_done_y_at_max_z={done_y_at_max_z_values.mean().item():.3f}")
        print(f"mean_done_abs_y_at_max_z={done_y_at_max_z_values.abs().mean().item():.3f}")
        print(f"mean_done_abs_yaw_at_max_z={done_yaw_at_max_z_values.mean().item():.4f}")
        print(f"mean_done_abs_yaw={done_yaw_values.mean().item():.4f}")
        for threshold_name, values in (
            ("max_z_after_x064", done_max_z_after_x064_values),
            ("max_z_after_x072", done_max_z_after_x072_values),
            ("max_x_at_z030", done_max_x_at_z030_values),
            ("max_x_at_z032", done_max_x_at_z032_values),
            ("max_x_at_z034", done_max_x_at_z034_values),
        ):
            valid_values = values[values > -1.0e8]
            print(f"{threshold_name}_rate={valid_values.numel() / max(values.numel(), 1):.4f}")
            if valid_values.numel() > 0:
                print(f"mean_done_{threshold_name}={valid_values.mean().item():.3f}")
                print(f"p95_done_{threshold_name}={torch.quantile(valid_values, 0.95).item():.3f}")
        print(f"mean_done_front_mean_x={done_front_mean_x_values.mean().item():.3f}")
        print(f"mean_done_front_min_x={done_front_min_x_values.mean().item():.3f}")
        print(f"mean_done_front_mean_z={done_front_mean_z_values.mean().item():.3f}")
        print(f"mean_done_front_contact_count={done_front_contact_count_values.mean().item():.3f}")
        print(f"front_pose_on_step_any_rate={done_front_pose_on_step_any_values.float().mean().item():.4f}")
        print(
            "front_pose_contact_on_step_any_rate="
            f"{done_front_pose_contact_on_step_any_values.float().mean().item():.4f}"
        )
        print(f"mean_done_rear_mean_x={done_rear_mean_x_values.mean().item():.3f}")
        print(f"mean_done_rear_min_x={done_rear_min_x_values.mean().item():.3f}")
        print(f"mean_done_rear_mean_z={done_rear_mean_z_values.mean().item():.3f}")
        print(f"mean_done_rear_contact_count={done_rear_contact_count_values.mean().item():.3f}")
        print(f"rear_pose_on_step_rate={done_rear_pose_on_step_values.float().mean().item():.4f}")
        print(f"mean_done_step={done_steps_values.mean().item():.1f}")
        if done_success_values.any():
            print(f"success_mean_x={done_x_values[done_success_values].mean().item():.3f}")
            print(f"success_mean_y={done_y_values[done_success_values].mean().item():.3f}")
            print(f"success_mean_abs_y={done_y_values[done_success_values].abs().mean().item():.3f}")
            print(f"success_p95_abs_y={torch.quantile(done_y_values[done_success_values].abs(), 0.95).item():.3f}")
            print(f"success_mean_z={done_z_values[done_success_values].mean().item():.3f}")
            print(f"success_mean_max_x={done_max_x_values[done_success_values].mean().item():.3f}")
            print(f"success_mean_max_z={done_max_z_values[done_success_values].mean().item():.3f}")
            print(f"success_mean_x_at_max_z={done_x_at_max_z_values[done_success_values].mean().item():.3f}")
            print(f"success_rear_mean_x={done_rear_mean_x_values[done_success_values].mean().item():.3f}")
            print(f"success_rear_min_x={done_rear_min_x_values[done_success_values].mean().item():.3f}")
            print(f"success_rear_mean_z={done_rear_mean_z_values[done_success_values].mean().item():.3f}")
            print(
                "success_rear_contact_count="
                f"{done_rear_contact_count_values[done_success_values].mean().item():.3f}"
            )
            print(f"success_rear_pose_on_step_rate={done_rear_pose_on_step_values[done_success_values].float().mean().item():.4f}")
            print(f"success_mean_step={done_steps_values[done_success_values].mean().item():.1f}")
            print(f"success_mean_pitch_projected={done_pitch_values[done_success_values].mean().item():.4f}")
            print(f"success_mean_roll_projected={done_roll_values[done_success_values].mean().item():.4f}")
            print(f"success_mean_abs_yaw={done_yaw_values[done_success_values].mean().item():.4f}")
        if timeout_values.any():
            print(f"timeout_mean_x={done_x_values[timeout_values].mean().item():.3f}")
            print(f"timeout_mean_y={done_y_values[timeout_values].mean().item():.3f}")
            print(f"timeout_mean_abs_y={done_y_values[timeout_values].abs().mean().item():.3f}")
            print(f"timeout_p95_abs_y={torch.quantile(done_y_values[timeout_values].abs(), 0.95).item():.3f}")
            print(f"timeout_mean_z={done_z_values[timeout_values].mean().item():.3f}")
            print(f"timeout_mean_max_x={done_max_x_values[timeout_values].mean().item():.3f}")
            print(f"timeout_mean_max_z={done_max_z_values[timeout_values].mean().item():.3f}")
            print(f"timeout_p95_max_z={torch.quantile(done_max_z_values[timeout_values], 0.95).item():.3f}")
            print(f"timeout_mean_x_at_max_z={done_x_at_max_z_values[timeout_values].mean().item():.3f}")
            print(f"timeout_mean_y_at_max_z={done_y_at_max_z_values[timeout_values].mean().item():.3f}")
            print(f"timeout_mean_abs_y_at_max_z={done_y_at_max_z_values[timeout_values].abs().mean().item():.3f}")
            print(f"timeout_mean_abs_yaw={done_yaw_values[timeout_values].mean().item():.4f}")
            print(f"timeout_mean_abs_yaw_at_max_z={done_yaw_at_max_z_values[timeout_values].mean().item():.4f}")
            print(f"timeout_rear_mean_x={done_rear_mean_x_values[timeout_values].mean().item():.3f}")
            print(f"timeout_rear_min_x={done_rear_min_x_values[timeout_values].mean().item():.3f}")
            print(f"timeout_rear_mean_z={done_rear_mean_z_values[timeout_values].mean().item():.3f}")
            print(
                "timeout_rear_contact_count="
                f"{done_rear_contact_count_values[timeout_values].mean().item():.3f}"
            )
            print(f"timeout_rear_pose_on_step_rate={done_rear_pose_on_step_values[timeout_values].float().mean().item():.4f}")
            print(f"timeout_mean_step={done_steps_values[timeout_values].mean().item():.1f}")
            print(f"timeout_mean_pitch_projected={done_pitch_values[timeout_values].mean().item():.4f}")
            print(f"timeout_mean_roll_projected={done_roll_values[timeout_values].mean().item():.4f}")
        if done_bad_yaw_values.any():
            print(f"bad_yaw_mean_x={done_x_values[done_bad_yaw_values].mean().item():.3f}")
            print(f"bad_yaw_mean_y={done_y_values[done_bad_yaw_values].mean().item():.3f}")
            print(f"bad_yaw_mean_abs_y={done_y_values[done_bad_yaw_values].abs().mean().item():.3f}")
            print(f"bad_yaw_mean_z={done_z_values[done_bad_yaw_values].mean().item():.3f}")
            print(f"bad_yaw_mean_max_x={done_max_x_values[done_bad_yaw_values].mean().item():.3f}")
            print(f"bad_yaw_mean_max_z={done_max_z_values[done_bad_yaw_values].mean().item():.3f}")
            print(f"bad_yaw_mean_abs_yaw={done_yaw_values[done_bad_yaw_values].mean().item():.4f}")
            print(f"bad_yaw_mean_step={done_steps_values[done_bad_yaw_values].mean().item():.1f}")
        if done_trunk_contact_values.any():
            print(f"trunk_contact_mean_x={done_x_values[done_trunk_contact_values].mean().item():.3f}")
            print(f"trunk_contact_mean_y={done_y_values[done_trunk_contact_values].mean().item():.3f}")
            print(f"trunk_contact_mean_abs_y={done_y_values[done_trunk_contact_values].abs().mean().item():.3f}")
            print(f"trunk_contact_mean_z={done_z_values[done_trunk_contact_values].mean().item():.3f}")
            print(f"trunk_contact_mean_max_x={done_max_x_values[done_trunk_contact_values].mean().item():.3f}")
            print(f"trunk_contact_mean_max_z={done_max_z_values[done_trunk_contact_values].mean().item():.3f}")
            print(
                "trunk_contact_front_pose_contact_on_step_any_rate="
                f"{done_front_pose_contact_on_step_any_values[done_trunk_contact_values].float().mean().item():.4f}"
            )
            print(f"trunk_contact_mean_step={done_steps_values[done_trunk_contact_values].mean().item():.1f}")
        if done_low_base_values.any():
            print(f"low_base_mean_x={done_x_values[done_low_base_values].mean().item():.3f}")
            print(f"low_base_mean_z={done_z_values[done_low_base_values].mean().item():.3f}")
            print(f"low_base_mean_step={done_steps_values[done_low_base_values].mean().item():.1f}")
    print(f"mean_abs_pitch_projected={max_pitch_sum / max(sampled_steps, 1):.4f}")
    print(f"mean_abs_roll_projected={max_roll_sum / max(sampled_steps, 1):.4f}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
