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
    parser = argparse.ArgumentParser(description="Evaluate a two-policy A1 stair controller.")
    parser.add_argument("--approach_checkpoint", required=True)
    parser.add_argument("--climb_checkpoint", required=True)
    parser.add_argument("--task", default="Gogo-A1-Stair-Climb-v0")
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--max_steps", type=int, default=1200)
    parser.add_argument("--switch_x", type=float, default=0.67)
    parser.add_argument("--switch_z", type=float, default=None)
    parser.add_argument("--min_switch_steps", type=int, default=8)
    parser.add_argument("--blend_steps", type=int, default=0)
    parser.add_argument("--near_step_only", action="store_true")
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

    reset_params = getattr(env_cfg.events.reset_base, "params", None)
    if isinstance(reset_params, dict) and "approach_probability" in reset_params:
        reset_params["approach_probability"] = 0.0 if args_cli.near_step_only else 1.0

    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.log_dir = str(Path(args_cli.approach_checkpoint).resolve().parent)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base_env = env.unwrapped

    approach_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    approach_runner.load(args_cli.approach_checkpoint)
    approach_policy = approach_runner.get_inference_policy(device=base_env.device)

    climb_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    climb_runner.load(args_cli.climb_checkpoint)
    climb_policy = climb_runner.get_inference_policy(device=base_env.device)

    robot = base_env.scene["robot"]
    rear_foot_body_ids, _ = robot.find_bodies(["RL_foot", "RR_foot"], preserve_order=True)
    contact_sensor = base_env.scene.sensors["contact_forces"]
    rear_contact_body_ids, _ = contact_sensor.find_bodies(["RL_foot", "RR_foot"], preserve_order=True)

    use_climb = torch.zeros(base_env.num_envs, dtype=torch.bool, device=base_env.device)
    switched_once = torch.zeros_like(use_climb)
    switch_step = torch.full((base_env.num_envs,), -1.0, dtype=torch.float32, device=base_env.device)

    completed = 0
    success_count = 0
    fall_count = 0
    bad_yaw_count = 0
    timeout_count = 0
    captured_done: list[dict[str, torch.Tensor]] = []
    max_pitch_sum = 0.0
    max_roll_sum = 0.0
    sampled_steps = 0

    original_reset_idx = base_env._reset_idx

    def get_termination_term(name: str) -> torch.Tensor:
        try:
            return base_env.termination_manager.get_term(name)
        except (KeyError, ValueError):
            return torch.zeros(base_env.num_envs, dtype=torch.bool, device=base_env.device)

    def capture_then_reset(env_ids):
        env_ids_tensor = torch.as_tensor(env_ids, device=base_env.device, dtype=torch.long)
        if env_ids_tensor.numel() > 0:
            root_pos = robot.data.root_pos_w[env_ids_tensor] - base_env.scene.env_origins[env_ids_tensor]
            rear_foot_pos = (
                robot.data.body_pos_w[env_ids_tensor][:, rear_foot_body_ids, :]
                - base_env.scene.env_origins[env_ids_tensor].unsqueeze(1)
            )
            rear_forces = contact_sensor.data.net_forces_w_history[env_ids_tensor][:, :, rear_contact_body_ids, :]
            rear_contacts = torch.max(torch.linalg.norm(rear_forces, dim=-1), dim=1)[0] > 0.5
            step_height = gogo_mdp._terrain_level_step_height(base_env, STAIR_STEP_HEIGHT_RANGE)[env_ids_tensor]
            rear_x_ok = rear_foot_pos[:, :, 0] >= STAIR_FIRST_RISER_X - 0.04
            rear_z_ok = (rear_foot_pos[:, :, 2] >= step_height.unsqueeze(1) - 0.07) & (
                rear_foot_pos[:, :, 2] <= step_height.unsqueeze(1) + 0.17
            )
            gravity_xy = torch.abs(robot.data.projected_gravity_b[env_ids_tensor, :2])
            _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[env_ids_tensor])
            yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
            captured_done.append(
                {
                    "x": root_pos[:, 0].float().detach().cpu(),
                    "z": root_pos[:, 2].float().detach().cpu(),
                    "pitch": gravity_xy[:, 0].float().detach().cpu(),
                    "roll": gravity_xy[:, 1].float().detach().cpu(),
                    "yaw": torch.abs(yaw).float().detach().cpu(),
                    "rear_mean_x": rear_foot_pos[:, :, 0].mean(dim=1).float().detach().cpu(),
                    "rear_min_x": rear_foot_pos[:, :, 0].min(dim=1).values.float().detach().cpu(),
                    "rear_mean_z": rear_foot_pos[:, :, 2].mean(dim=1).float().detach().cpu(),
                    "rear_contact_count": rear_contacts.sum(dim=1).float().detach().cpu(),
                    "rear_pose_on_step": torch.all(rear_x_ok & rear_z_ok, dim=1).detach().cpu(),
                    "success": get_termination_term("success")[env_ids_tensor].detach().cpu(),
                    "fall": get_termination_term("fall")[env_ids_tensor].detach().cpu(),
                    "bad_yaw": get_termination_term("bad_yaw")[env_ids_tensor].detach().cpu(),
                    "time_out": get_termination_term("time_out")[env_ids_tensor].detach().cpu(),
                    "steps": base_env.episode_length_buf[env_ids_tensor].float().detach().cpu(),
                    "switched": switched_once[env_ids_tensor].detach().cpu(),
                    "switch_step": switch_step[env_ids_tensor].float().detach().cpu(),
                }
            )
            use_climb[env_ids_tensor] = False
            switched_once[env_ids_tensor] = False
            switch_step[env_ids_tensor] = -1.0
        return original_reset_idx(env_ids)

    base_env._reset_idx = capture_then_reset

    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.max_steps):
            root_pos = robot.data.root_pos_w - base_env.scene.env_origins
            can_switch = base_env.episode_length_buf >= args_cli.min_switch_steps
            switch_condition = (root_pos[:, 0] >= args_cli.switch_x) & can_switch
            if args_cli.switch_z is not None:
                switch_condition &= root_pos[:, 2] >= args_cli.switch_z
            newly_switched = switch_condition & ~switched_once
            switch_step[newly_switched] = base_env.episode_length_buf[newly_switched].to(torch.float32)
            use_climb |= switch_condition
            switched_once |= newly_switched

            approach_actions = approach_policy(obs)
            climb_actions = climb_policy(obs)
            if args_cli.blend_steps > 0:
                blend_progress = torch.clamp(
                    (base_env.episode_length_buf.to(torch.float32) - switch_step)
                    / float(args_cli.blend_steps),
                    min=0.0,
                    max=1.0,
                )
                blend_alpha = torch.where(switched_once, blend_progress, torch.zeros_like(blend_progress))
                actions = (1.0 - blend_alpha.unsqueeze(1)) * approach_actions + blend_alpha.unsqueeze(1) * climb_actions
            else:
                actions = torch.where(use_climb.unsqueeze(1), climb_actions, approach_actions)
            obs, _, dones, _ = env.step(actions)

            success = get_termination_term("success")
            fall = get_termination_term("fall")
            time_out = get_termination_term("time_out")
            bad_yaw = get_termination_term("bad_yaw")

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
                timeout_count += int(time_out[done_mask].sum().cpu())
                completed += done_count
                if completed >= args_cli.episodes:
                    break

    total = max(completed, 1)
    print(f"completed_episodes={completed}")
    print(f"success_rate={success_count / total:.4f} success_count={success_count}")
    print(f"fall_rate={fall_count / total:.4f} fall_count={fall_count}")
    print(f"bad_yaw_rate={bad_yaw_count / total:.4f} bad_yaw_count={bad_yaw_count}")
    print(f"timeout_rate={timeout_count / total:.4f} timeout_count={timeout_count}")
    if captured_done:
        done_x_values = torch.cat([entry["x"] for entry in captured_done])
        done_z_values = torch.cat([entry["z"] for entry in captured_done])
        done_pitch_values = torch.cat([entry["pitch"] for entry in captured_done])
        done_roll_values = torch.cat([entry["roll"] for entry in captured_done])
        done_yaw_values = torch.cat([entry["yaw"] for entry in captured_done])
        done_rear_mean_x_values = torch.cat([entry["rear_mean_x"] for entry in captured_done])
        done_rear_min_x_values = torch.cat([entry["rear_min_x"] for entry in captured_done])
        done_rear_mean_z_values = torch.cat([entry["rear_mean_z"] for entry in captured_done])
        done_rear_contact_count_values = torch.cat([entry["rear_contact_count"] for entry in captured_done])
        done_rear_pose_on_step_values = torch.cat([entry["rear_pose_on_step"] for entry in captured_done]).to(torch.bool)
        done_steps_values = torch.cat([entry["steps"] for entry in captured_done])
        done_success_values = torch.cat([entry["success"] for entry in captured_done]).to(torch.bool)
        done_fall_values = torch.cat([entry["fall"] for entry in captured_done]).to(torch.bool)
        timeout_values = torch.cat([entry["time_out"] for entry in captured_done]).to(torch.bool)
        switched_values = torch.cat([entry["switched"] for entry in captured_done]).to(torch.bool)
        switch_step_values = torch.cat([entry["switch_step"] for entry in captured_done])

        valid_switch_steps = switch_step_values[switch_step_values >= 0.0]
        print(f"switch_rate={switched_values.float().mean().item():.4f}")
        if valid_switch_steps.numel() > 0:
            print(f"mean_switch_step={valid_switch_steps.mean().item():.1f}")
        print(f"mean_done_x={done_x_values.mean().item():.3f}")
        print(f"mean_done_z={done_z_values.mean().item():.3f}")
        print(f"mean_done_abs_yaw={done_yaw_values.mean().item():.4f}")
        print(f"mean_done_rear_mean_x={done_rear_mean_x_values.mean().item():.3f}")
        print(f"mean_done_rear_min_x={done_rear_min_x_values.mean().item():.3f}")
        print(f"mean_done_rear_mean_z={done_rear_mean_z_values.mean().item():.3f}")
        print(f"mean_done_rear_contact_count={done_rear_contact_count_values.mean().item():.3f}")
        print(f"rear_pose_on_step_rate={done_rear_pose_on_step_values.float().mean().item():.4f}")
        print(f"mean_done_step={done_steps_values.mean().item():.1f}")
        if done_success_values.any():
            print(f"success_mean_x={done_x_values[done_success_values].mean().item():.3f}")
            print(f"success_mean_z={done_z_values[done_success_values].mean().item():.3f}")
            print(f"success_rear_mean_x={done_rear_mean_x_values[done_success_values].mean().item():.3f}")
            print(f"success_rear_min_x={done_rear_min_x_values[done_success_values].mean().item():.3f}")
            print(f"success_rear_mean_z={done_rear_mean_z_values[done_success_values].mean().item():.3f}")
            print(
                "success_rear_contact_count="
                f"{done_rear_contact_count_values[done_success_values].mean().item():.3f}"
            )
            print(
                "success_rear_pose_on_step_rate="
                f"{done_rear_pose_on_step_values[done_success_values].float().mean().item():.4f}"
            )
            print(f"success_switch_rate={switched_values[done_success_values].float().mean().item():.4f}")
            print(f"success_mean_step={done_steps_values[done_success_values].mean().item():.1f}")
            print(f"success_mean_pitch_projected={done_pitch_values[done_success_values].mean().item():.4f}")
            print(f"success_mean_roll_projected={done_roll_values[done_success_values].mean().item():.4f}")
            print(f"success_mean_abs_yaw={done_yaw_values[done_success_values].mean().item():.4f}")
        if timeout_values.any():
            print(f"timeout_mean_x={done_x_values[timeout_values].mean().item():.3f}")
            print(f"timeout_mean_z={done_z_values[timeout_values].mean().item():.3f}")
            print(f"timeout_mean_abs_yaw={done_yaw_values[timeout_values].mean().item():.4f}")
            print(f"timeout_rear_mean_x={done_rear_mean_x_values[timeout_values].mean().item():.3f}")
            print(f"timeout_rear_min_x={done_rear_min_x_values[timeout_values].mean().item():.3f}")
            print(f"timeout_rear_mean_z={done_rear_mean_z_values[timeout_values].mean().item():.3f}")
            print(
                "timeout_rear_contact_count="
                f"{done_rear_contact_count_values[timeout_values].mean().item():.3f}"
            )
            print(
                "timeout_rear_pose_on_step_rate="
                f"{done_rear_pose_on_step_values[timeout_values].float().mean().item():.4f}"
            )
            print(f"timeout_switch_rate={switched_values[timeout_values].float().mean().item():.4f}")
            print(f"timeout_mean_step={done_steps_values[timeout_values].mean().item():.1f}")
            print(f"timeout_mean_pitch_projected={done_pitch_values[timeout_values].mean().item():.4f}")
            print(f"timeout_mean_roll_projected={done_roll_values[timeout_values].mean().item():.4f}")
        if done_fall_values.any():
            print(f"fall_switch_rate={switched_values[done_fall_values].float().mean().item():.4f}")
            print(f"fall_mean_step={done_steps_values[done_fall_values].mean().item():.1f}")
    print(f"mean_abs_pitch_projected={max_pitch_sum / max(sampled_steps, 1):.4f}")
    print(f"mean_abs_roll_projected={max_roll_sum / max(sampled_steps, 1):.4f}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
