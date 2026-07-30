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
    parser = argparse.ArgumentParser(description="Evaluate flat approach, bridge, and finisher stages.")
    parser.add_argument("--flat_checkpoint", required=True)
    parser.add_argument("--bridge_checkpoint", required=True)
    parser.add_argument("--finisher_checkpoint", required=True)
    parser.add_argument("--task", default="Gogo-A1-Stair-Climb-v0")
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--max_steps", type=int, default=600)
    parser.add_argument("--stage1_x", type=float, default=0.58)
    parser.add_argument("--stage2_x", type=float, default=0.70)
    parser.add_argument("--flat_cmd_x", type=float, default=0.25)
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
from isaaclab_ext.a1_locomotion.env_cfg import (  # noqa: E402
    STAIR_FIRST_RISER_X,
    STAIR_STEP_HEIGHT_RANGE,
    STAIR_TARGET_BASE_CLEARANCE,
    STAIR_TARGET_X,
)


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
    reset_params = getattr(env_cfg.events.reset_base, "params", None)
    if isinstance(reset_params, dict) and "dataset_path" in reset_params:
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
    env_cfg.log_dir = str(Path(args_cli.finisher_checkpoint).resolve().parent)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base_env = env.unwrapped
    device = base_env.device
    robot = base_env.scene["robot"]
    flat_actor = load_flat_actor(args_cli.flat_checkpoint, device)

    bridge_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    bridge_runner.load(args_cli.bridge_checkpoint)
    bridge_policy = bridge_runner.get_inference_policy(device=device)

    finisher_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    finisher_runner.load(args_cli.finisher_checkpoint)
    finisher_policy = finisher_runner.get_inference_policy(device=device)

    foot_body_ids, _ = robot.find_bodies(["RL_foot", "RR_foot"], preserve_order=True)
    contact_sensor = base_env.scene.sensors["contact_forces"]
    rear_contact_body_ids, _ = contact_sensor.find_bodies(["RL_foot", "RR_foot"], preserve_order=True)
    flat_last_action = torch.zeros((base_env.num_envs, 12), dtype=torch.float32, device=device)
    stage = torch.zeros(base_env.num_envs, dtype=torch.long, device=device)

    completed = 0
    final_success_count = 0
    fall_count = 0
    bad_yaw_count = 0
    timeout_count = 0
    captured_done: list[dict[str, torch.Tensor]] = []
    original_reset_idx = base_env._reset_idx

    def final_success_mask() -> torch.Tensor:
        root_pos = robot.data.root_pos_w - base_env.scene.env_origins
        step_height = gogo_mdp._terrain_level_step_height(base_env, STAIR_STEP_HEIGHT_RANGE)
        target_height = step_height + STAIR_TARGET_BASE_CLEARANCE
        gravity_xy = torch.abs(robot.data.projected_gravity_b[:, :2])
        _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        rear_foot_pos = robot.data.body_pos_w[:, foot_body_ids, :] - base_env.scene.env_origins.unsqueeze(1)
        rear_forces = contact_sensor.data.net_forces_w_history[:, :, rear_contact_body_ids, :]
        rear_contacts = torch.max(torch.linalg.norm(rear_forces, dim=-1), dim=1)[0] > 0.5
        rear_x_ok = rear_foot_pos[:, :, 0] >= STAIR_FIRST_RISER_X - 0.02
        rear_z_ok = (rear_foot_pos[:, :, 2] >= step_height.unsqueeze(1) - 0.07) & (
            rear_foot_pos[:, :, 2] <= step_height.unsqueeze(1) + 0.17
        )
        return (
            (root_pos[:, 0] >= STAIR_TARGET_X)
            & (root_pos[:, 2] >= target_height)
            & (gravity_xy[:, 0] < 0.58)
            & (gravity_xy[:, 1] < 0.42)
            & (torch.abs(yaw) < 0.45)
            & torch.all(rear_x_ok & rear_z_ok, dim=1)
            & (rear_contacts.sum(dim=1) >= 2)
        )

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

    def capture_then_reset(env_ids):
        env_ids_tensor = torch.as_tensor(env_ids, device=device, dtype=torch.long)
        if env_ids_tensor.numel() > 0:
            root_pos = robot.data.root_pos_w[env_ids_tensor] - base_env.scene.env_origins[env_ids_tensor]
            _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[env_ids_tensor])
            yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
            try:
                fall = base_env.termination_manager.get_term("fall")[env_ids_tensor]
            except (KeyError, ValueError):
                fall = torch.zeros(env_ids_tensor.numel(), dtype=torch.bool, device=device)
            try:
                bad_yaw = base_env.termination_manager.get_term("bad_yaw")[env_ids_tensor]
            except (KeyError, ValueError):
                bad_yaw = torch.zeros(env_ids_tensor.numel(), dtype=torch.bool, device=device)
            try:
                time_out = base_env.termination_manager.get_term("time_out")[env_ids_tensor]
            except (KeyError, ValueError):
                time_out = torch.zeros(env_ids_tensor.numel(), dtype=torch.bool, device=device)
            captured_done.append(
                {
                    "x": root_pos[:, 0].detach().cpu(),
                    "z": root_pos[:, 2].detach().cpu(),
                    "yaw": torch.abs(yaw).detach().cpu(),
                    "stage": stage[env_ids_tensor].detach().cpu(),
                    "steps": base_env.episode_length_buf[env_ids_tensor].float().detach().cpu(),
                    "final_success": final_success_mask()[env_ids_tensor].detach().cpu(),
                    "fall": fall.detach().cpu(),
                    "bad_yaw": bad_yaw.detach().cpu(),
                    "time_out": time_out.detach().cpu(),
                }
            )
            stage[env_ids_tensor] = 0
            flat_last_action[env_ids_tensor] = 0.0
        return original_reset_idx(env_ids)

    base_env._reset_idx = capture_then_reset
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.max_steps):
            captured_before_step = len(captured_done)
            root_pos = robot.data.root_pos_w - base_env.scene.env_origins
            stage = torch.where((stage == 0) & (root_pos[:, 0] >= args_cli.stage1_x), torch.ones_like(stage), stage)
            stage = torch.where((stage == 1) & (root_pos[:, 0] >= args_cli.stage2_x), torch.full_like(stage, 2), stage)

            flat_actions = flat_policy_actions()
            bridge_actions = bridge_policy(obs)
            finisher_actions = finisher_policy(obs)
            actions = torch.where(stage.unsqueeze(1) == 0, flat_actions, bridge_actions)
            actions = torch.where(stage.unsqueeze(1) == 2, finisher_actions, actions)
            flat_last_action = actions.detach()
            obs, _, dones, _ = env.step(actions)

            final_success = final_success_mask()
            final_success_only = final_success & ~dones.to(torch.bool)
            if final_success_only.any():
                capture_then_reset(torch.nonzero(final_success_only, as_tuple=False).squeeze(-1))
                obs = env.get_observations()

            new_entries = captured_done[captured_before_step:]
            done_count = sum(int(entry["x"].numel()) for entry in new_entries)
            if done_count:
                final_success_count += sum(int(entry["final_success"].sum()) for entry in new_entries)
                fall_count += sum(int(entry["fall"].sum()) for entry in new_entries)
                bad_yaw_count += sum(int(entry["bad_yaw"].sum()) for entry in new_entries)
                timeout_count += sum(int(entry["time_out"].sum()) for entry in new_entries)
                completed += done_count
                if completed >= args_cli.episodes:
                    break

    total = max(completed, 1)
    print(f"completed_episodes={completed}")
    print(f"final_success_rate={final_success_count / total:.4f} final_success_count={final_success_count}")
    print(f"fall_rate={fall_count / total:.4f} fall_count={fall_count}")
    print(f"bad_yaw_rate={bad_yaw_count / total:.4f} bad_yaw_count={bad_yaw_count}")
    print(f"timeout_rate={timeout_count / total:.4f} timeout_count={timeout_count}")
    if captured_done:
        x_values = torch.cat([entry["x"] for entry in captured_done])
        z_values = torch.cat([entry["z"] for entry in captured_done])
        yaw_values = torch.cat([entry["yaw"] for entry in captured_done])
        stage_values = torch.cat([entry["stage"] for entry in captured_done])
        final_success_values = torch.cat([entry["final_success"] for entry in captured_done]).to(torch.bool)
        print(f"mean_done_x={x_values.mean().item():.3f}")
        print(f"mean_done_z={z_values.mean().item():.3f}")
        print(f"mean_done_abs_yaw={yaw_values.mean().item():.4f}")
        for stage_id in (0, 1, 2):
            mask = stage_values == stage_id
            if mask.any():
                print(f"stage{stage_id}_done_rate={mask.float().mean().item():.4f}")
        if final_success_values.any():
            print(f"success_mean_x={x_values[final_success_values].mean().item():.3f}")
            print(f"success_mean_abs_yaw={yaw_values[final_success_values].mean().item():.4f}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
