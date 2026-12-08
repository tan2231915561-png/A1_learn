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
    parser = argparse.ArgumentParser(description="Evaluate flat-walk approach plus stair finisher.")
    parser.add_argument("--flat_checkpoint", required=True)
    parser.add_argument("--climb_checkpoint", required=True)
    parser.add_argument("--task", default="Gogo-A1-Stair-Climb-v0")
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--max_steps", type=int, default=600)
    parser.add_argument("--episode_length_s", type=float, default=None)
    parser.add_argument("--switch_x", type=float, default=0.58)
    parser.add_argument("--flat_cmd_x", type=float, default=0.25)
    parser.add_argument("--climb_cmd_x", type=float, default=None)
    parser.add_argument("--approach_obs_mode", choices=("flat", "goal"), default="flat")
    parser.add_argument("--min_switch_steps", type=int, default=8)
    parser.add_argument("--max_switch_abs_yaw", type=float, default=None)
    parser.add_argument("--max_switch_abs_y", type=float, default=None)
    parser.add_argument("--max_switch_abs_pitch", type=float, default=None)
    parser.add_argument("--max_switch_abs_roll", type=float, default=None)
    parser.add_argument(
        "--terrain_level",
        type=int,
        default=None,
        help="Lock every environment to a fixed terrain row for per-height evaluation.",
    )
    parser.add_argument(
        "--force_approach_reset",
        action="store_true",
        help="Evaluate from a full ground-approach reset even if the training cfg uses dataset or mixed resets.",
    )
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


def load_flat_actor(path: str, device: str, obs_dim: int = 47) -> nn.Sequential:
    state = torch.load(path, weights_only=False, map_location=device)["model_state_dict"]
    actor = nn.Sequential(
        nn.Linear(obs_dim, 256),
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
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.observations.critic.enable_corruption = False
    env_cfg.events.base_external_force_torque = None
    env_cfg.events.push_robot = None
    reset_params = getattr(env_cfg.events.reset_base, "params", None)
    if args_cli.force_approach_reset:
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
    elif isinstance(reset_params, dict) and "approach_probability" in reset_params:
        reset_params["approach_probability"] = 1.0
    if args_cli.climb_cmd_x is not None:
        env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.climb_cmd_x, args_cli.climb_cmd_x)
        env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    if args_cli.terrain_level is not None:
        env_cfg.curriculum.terrain_levels = None
        env_cfg.scene.terrain.max_init_terrain_level = args_cli.terrain_level
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.log_dir = str(Path(args_cli.climb_checkpoint).resolve().parent)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base_env = env.unwrapped
    device = base_env.device

    def lock_terrain_level() -> None:
        if args_cli.terrain_level is None:
            return
        terrain = base_env.scene.terrain
        levels = getattr(terrain, "terrain_levels", None)
        origins = getattr(terrain, "terrain_origins", None)
        types = getattr(terrain, "terrain_types", None)
        if levels is None or origins is None or types is None:
            raise RuntimeError("--terrain_level requires generated terrain origins.")
        level = max(0, min(int(args_cli.terrain_level), int(origins.shape[0]) - 1))
        levels[:] = level
        terrain.env_origins[:] = origins[levels, types]

    lock_terrain_level()
    if args_cli.terrain_level is not None:
        env.reset()
        lock_terrain_level()

    fixed_step_height = gogo_mdp._terrain_level_step_height(base_env, STAIR_STEP_HEIGHT_RANGE).mean().item()
    if args_cli.terrain_level is not None:
        print(f"terrain_level={args_cli.terrain_level} mean_step_height_est={fixed_step_height:.4f}")
    approach_obs_dim = 50 if args_cli.approach_obs_mode == "goal" else 47
    flat_actor = load_flat_actor(args_cli.flat_checkpoint, device, obs_dim=approach_obs_dim)

    climb_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    climb_runner.load(args_cli.climb_checkpoint)
    climb_policy = climb_runner.get_inference_policy(device=device)

    robot = base_env.scene["robot"]
    rear_foot_body_ids, _ = robot.find_bodies(["RL_foot", "RR_foot"], preserve_order=True)
    contact_sensor = base_env.scene.sensors["contact_forces"]
    rear_contact_body_ids, _ = contact_sensor.find_bodies(["RL_foot", "RR_foot"], preserve_order=True)

    use_climb = torch.zeros(base_env.num_envs, dtype=torch.bool, device=device)
    switched_once = torch.zeros_like(use_climb)
    switch_step = torch.full((base_env.num_envs,), -1.0, dtype=torch.float32, device=device)
    flat_last_action = torch.zeros((base_env.num_envs, 12), dtype=torch.float32, device=device)

    completed = 0
    success_count = 0
    fall_count = 0
    bad_yaw_count = 0
    trunk_contact_count = 0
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
            return torch.zeros(base_env.num_envs, dtype=torch.bool, device=device)

    def flat_policy_actions() -> torch.Tensor:
        command = torch.zeros((base_env.num_envs, 3), dtype=torch.float32, device=device)
        command[:, 0] = args_cli.flat_cmd_x
        phase = torch.remainder(base_env.episode_length_buf.to(torch.float32) * base_env.step_dt * 1.6, 1.0)
        angle = 2.0 * math.pi * phase
        gait_phase = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)
        obs = torch.cat(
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
        if args_cli.approach_obs_mode == "goal":
            root_pos = robot.data.root_pos_w - base_env.scene.env_origins
            _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
            yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
            handoff_state = torch.stack(
                (
                    torch.clamp((args_cli.switch_x - root_pos[:, 0]) / 1.0, min=-0.35, max=1.20),
                    torch.clamp(root_pos[:, 1] / 0.5, min=-1.0, max=1.0),
                    torch.clamp(yaw / 1.0, min=-1.0, max=1.0),
                ),
                dim=1,
            )
            obs = torch.cat((obs, handoff_state), dim=1)
        return flat_actor(obs)

    def capture_then_reset(env_ids):
        env_ids_tensor = torch.as_tensor(env_ids, device=device, dtype=torch.long)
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
                    "trunk_contact": get_termination_term("trunk_contact")[env_ids_tensor].detach().cpu(),
                    "time_out": get_termination_term("time_out")[env_ids_tensor].detach().cpu(),
                    "steps": base_env.episode_length_buf[env_ids_tensor].float().detach().cpu(),
                    "switched": switched_once[env_ids_tensor].detach().cpu(),
                    "switch_step": switch_step[env_ids_tensor].float().detach().cpu(),
                }
            )
            use_climb[env_ids_tensor] = False
            switched_once[env_ids_tensor] = False
            switch_step[env_ids_tensor] = -1.0
            flat_last_action[env_ids_tensor] = 0.0
        result = original_reset_idx(env_ids)
        lock_terrain_level()
        return result

    base_env._reset_idx = capture_then_reset

    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.max_steps):
            root_pos = robot.data.root_pos_w - base_env.scene.env_origins
            can_switch = base_env.episode_length_buf >= args_cli.min_switch_steps
            switch_condition = (root_pos[:, 0] >= args_cli.switch_x) & can_switch
            if args_cli.max_switch_abs_yaw is not None:
                _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
                yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
                switch_condition &= torch.abs(yaw) <= args_cli.max_switch_abs_yaw
            if args_cli.max_switch_abs_y is not None:
                switch_condition &= torch.abs(root_pos[:, 1]) <= args_cli.max_switch_abs_y
            if args_cli.max_switch_abs_pitch is not None:
                switch_condition &= torch.abs(robot.data.projected_gravity_b[:, 0]) <= args_cli.max_switch_abs_pitch
            if args_cli.max_switch_abs_roll is not None:
                switch_condition &= torch.abs(robot.data.projected_gravity_b[:, 1]) <= args_cli.max_switch_abs_roll
            newly_switched = switch_condition & ~switched_once
            switch_step[newly_switched] = base_env.episode_length_buf[newly_switched].to(torch.float32)
            use_climb |= switch_condition
            switched_once |= newly_switched

            flat_actions = flat_policy_actions()
            climb_actions = climb_policy(obs)
            actions = torch.where(use_climb.unsqueeze(1), climb_actions, flat_actions)
            flat_last_action = actions.detach()
            obs, _, dones, _ = env.step(actions)

            success = get_termination_term("success")
            fall = get_termination_term("fall")
            time_out = get_termination_term("time_out")
            bad_yaw = get_termination_term("bad_yaw")
            trunk_contact = get_termination_term("trunk_contact")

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
                timeout_count += int(time_out[done_mask].sum().cpu())
                completed += done_count
                if completed >= args_cli.episodes:
                    break

    total = max(completed, 1)
    print(f"completed_episodes={completed}")
    print(f"success_rate={success_count / total:.4f} success_count={success_count}")
    print(f"fall_rate={fall_count / total:.4f} fall_count={fall_count}")
    print(f"bad_yaw_rate={bad_yaw_count / total:.4f} bad_yaw_count={bad_yaw_count}")
    print(f"trunk_contact_rate={trunk_contact_count / total:.4f} trunk_contact_count={trunk_contact_count}")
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
        trunk_contact_values = torch.cat([entry["trunk_contact"] for entry in captured_done]).to(torch.bool)
        timeout_values = torch.cat([entry["time_out"] for entry in captured_done]).to(torch.bool)
        switched_values = torch.cat([entry["switched"] for entry in captured_done]).to(torch.bool)
        switch_step_values = torch.cat([entry["switch_step"] for entry in captured_done])
        valid_switch_steps = switch_step_values[switch_step_values >= 0.0]
        timeout_switched_values = timeout_values & switched_values
        timeout_unswitched_values = timeout_values & ~switched_values
        trunk_contact_switched_values = trunk_contact_values & switched_values
        trunk_contact_unswitched_values = trunk_contact_values & ~switched_values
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
        print(f"trunk_contact_switched_rate={trunk_contact_switched_values.float().mean().item():.4f}")
        print(f"trunk_contact_unswitched_rate={trunk_contact_unswitched_values.float().mean().item():.4f}")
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
            print(f"timeout_switch_rate={switched_values[timeout_values].float().mean().item():.4f}")
            print(f"timeout_switched_rate={timeout_switched_values.float().mean().item():.4f}")
            print(f"timeout_unswitched_rate={timeout_unswitched_values.float().mean().item():.4f}")
            print(f"timeout_mean_step={done_steps_values[timeout_values].mean().item():.1f}")
    print(f"mean_abs_pitch_projected={max_pitch_sum / max(sampled_steps, 1):.4f}")
    print(f"mean_abs_roll_projected={max_roll_sum / max(sampled_steps, 1):.4f}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
