#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(__file__).resolve().parents[2] / "IsaacLab"
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

from isaaclab.app import AppLauncher

import cli_args


def _round_float(value: float, ndigits: int = 6) -> float:
    return round(float(value), ndigits)


def _round_list(values, ndigits: int = 6) -> list[float]:
    return [_round_float(value, ndigits) for value in values]


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose DreamWaQ stair failure states without modifying training.")
    parser.add_argument("--task", default="Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairs-Play-v0")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--command_x", type=float, default=0.35)
    parser.add_argument("--command_y", type=float, default=0.0)
    parser.add_argument("--command_yaw", type=float, default=0.0)
    parser.add_argument("--terrain_types", default="pyramid_stairs_inv")
    parser.add_argument("--terrain_difficulty_min", type=float, default=0.5)
    parser.add_argument("--terrain_difficulty_max", type=float, default=1.0)
    parser.add_argument("--desired_foot_clearance", type=float, default=0.08)
    parser.add_argument("--max_failure_reports", type=int, default=12)
    parser.add_argument(
        "--fixed_reset_local_x",
        type=float,
        default=None,
        help="If set, force every reset to this terrain-origin-relative x position for reset/yaw slice probes.",
    )
    parser.add_argument("--fixed_reset_local_y", type=float, default=0.0)
    parser.add_argument("--fixed_reset_yaw_deg", type=float, default=0.0)
    parser.add_argument(
        "--fixed_reset_base_height",
        type=float,
        default=0.42,
        help="Terrain-origin-relative base z used with --fixed_reset_local_x.",
    )
    parser.add_argument("--output", default=None)
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    env = None

    try:
        import gymnasium as gym
        import torch
        import isaaclab.utils.math as math_utils
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.utils import parse_env_cfg
        from rsl_rl.runners import OnPolicyRunner

        import isaaclab_ext.a1_locomotion  # noqa: F401

        if not args.checkpoint:
            raise ValueError("--checkpoint is required")

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        env_cfg.seed = args.seed
        terrain_generator = getattr(env_cfg.scene.terrain, "terrain_generator", None)
        if terrain_generator is not None:
            if args.terrain_difficulty_min is not None or args.terrain_difficulty_max is not None:
                if args.terrain_difficulty_min is None or args.terrain_difficulty_max is None:
                    raise ValueError("--terrain_difficulty_min and --terrain_difficulty_max must be set together")
                terrain_generator.difficulty_range = (args.terrain_difficulty_min, args.terrain_difficulty_max)
            if args.terrain_types:
                requested = [name.strip() for name in args.terrain_types.split(",") if name.strip()]
                missing = [name for name in requested if name not in terrain_generator.sub_terrains]
                if missing:
                    raise ValueError(f"Unknown terrain types: {missing}")
                terrain_generator.sub_terrains = {name: terrain_generator.sub_terrains[name] for name in requested}

        agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, args)
        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint)
        policy_nn = runner.alg.policy
        policy_nn.eval()
        policy_nn.to(agent_cfg.device)

        base_env = env.unwrapped
        robot = base_env.scene["robot"]
        terrain = base_env.scene["terrain"]
        height_scanner = base_env.scene["height_scanner"]
        command = base_env.command_manager.get_command("base_velocity")
        fixed_command = torch.tensor(
            [args.command_x, args.command_y, args.command_yaw],
            dtype=command.dtype,
            device=command.device,
        )
        command[:] = fixed_command

        foot_body_ids, foot_body_names = robot.find_bodies(
            ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
        )
        joint_names = list(robot.joint_names)
        action_term = base_env.action_manager.get_term("joint_pos")
        soft_joint_limits = robot.data.soft_joint_pos_limits
        eps = torch.finfo(torch.float32).eps

        def apply_fixed_reset(env_ids: torch.Tensor | None = None) -> None:
            if args.fixed_reset_local_x is None:
                return
            if env_ids is None:
                env_ids = torch.arange(base_env.num_envs, dtype=torch.long, device=base_env.device)
            else:
                env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=base_env.device)
            if env_ids.numel() == 0:
                return

            root_states = robot.data.default_root_state[env_ids].clone()
            local_pos = torch.empty((env_ids.numel(), 3), dtype=torch.float32, device=base_env.device)
            local_pos[:, 0] = float(args.fixed_reset_local_x)
            local_pos[:, 1] = float(args.fixed_reset_local_y)
            local_pos[:, 2] = float(args.fixed_reset_base_height)
            positions = base_env.scene.env_origins[env_ids] + local_pos

            yaw = torch.full(
                (env_ids.numel(),),
                float(args.fixed_reset_yaw_deg) * torch.pi / 180.0,
                dtype=torch.float32,
                device=base_env.device,
            )
            zeros = torch.zeros_like(yaw)
            orientations = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)
            velocities = torch.zeros_like(root_states[:, 7:13])

            robot.write_root_pose_to_sim(torch.cat((positions, orientations), dim=-1), env_ids=env_ids)
            robot.write_root_velocity_to_sim(velocities, env_ids=env_ids)
            robot.write_joint_state_to_sim(
                robot.data.default_joint_pos[env_ids],
                torch.zeros_like(robot.data.default_joint_vel[env_ids]),
                env_ids=env_ids,
            )
            base_env.scene.write_data_to_sim()
            try:
                height_scanner.update(base_env.step_dt, force_recompute=True)
            except TypeError:
                height_scanner.update(base_env.step_dt)

        def current_joint_target(actions: torch.Tensor) -> torch.Tensor:
            scale = action_term._scale
            offset = action_term._offset
            if not torch.is_tensor(scale):
                scale = torch.tensor(scale, dtype=actions.dtype, device=actions.device)
            else:
                scale = scale.to(dtype=actions.dtype, device=actions.device)
            if not torch.is_tensor(offset):
                offset = torch.tensor(offset, dtype=actions.dtype, device=actions.device)
            else:
                offset = offset.to(dtype=actions.dtype, device=actions.device)

            target = actions * scale + offset
            clip = getattr(action_term, "_clip", None)
            if clip is not None:
                clip = clip.to(dtype=target.dtype, device=target.device)
                target = torch.clamp(target, min=clip[:, :, 0], max=clip[:, :, 1])
            return target

        def joint_limit_stats() -> tuple[torch.Tensor, torch.Tensor]:
            lower = soft_joint_limits[:, :, 0]
            upper = soft_joint_limits[:, :, 1]
            joint_pos = robot.data.joint_pos
            violation = torch.clamp(lower - joint_pos, min=0.0) + torch.clamp(joint_pos - upper, min=0.0)
            return torch.sum(violation, dim=1), torch.max(violation, dim=1).values

        def foot_terrain_stats() -> dict[str, torch.Tensor]:
            foot_pos_w = robot.data.body_pos_w[:, foot_body_ids, :]
            foot_vel_w = robot.data.body_lin_vel_w[:, foot_body_ids, :]
            ray_hits_w = height_scanner.data.ray_hits_w
            foot_xy = foot_pos_w[..., :2]
            ray_xy = ray_hits_w[..., :2]
            foot_to_ray_dist_sq = torch.sum(torch.square(foot_xy.unsqueeze(2) - ray_xy.unsqueeze(1)), dim=-1)
            nearest_ray_ids = torch.argmin(foot_to_ray_dist_sq, dim=-1)
            ray_z = ray_hits_w[..., 2].unsqueeze(1).expand(-1, foot_pos_w.shape[1], -1)
            terrain_z = torch.gather(ray_z, dim=2, index=nearest_ray_ids.unsqueeze(-1)).squeeze(-1)
            nearest_ray_xy = torch.gather(
                ray_xy.unsqueeze(1).expand(-1, foot_pos_w.shape[1], -1, -1),
                dim=2,
                index=nearest_ray_ids.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 2),
            ).squeeze(2)
            clearance = foot_pos_w[..., 2] - terrain_z
            speed_xy = torch.linalg.norm(foot_vel_w[..., :2], dim=-1)
            height_error = torch.square(float(args.desired_foot_clearance) - clearance)
            low_clearance = clearance < float(args.desired_foot_clearance)
            env_origins = base_env.scene.env_origins
            root_pos_w = robot.data.root_pos_w
            _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
            cos_yaw = torch.cos(yaw).unsqueeze(1)
            sin_yaw = torch.sin(yaw).unsqueeze(1)
            foot_rel_x = foot_pos_w[..., 0] - root_pos_w[:, 0].unsqueeze(1)
            foot_rel_y = foot_pos_w[..., 1] - root_pos_w[:, 1].unsqueeze(1)
            ray_rel_x = nearest_ray_xy[..., 0] - root_pos_w[:, 0].unsqueeze(1)
            ray_rel_y = nearest_ray_xy[..., 1] - root_pos_w[:, 1].unsqueeze(1)
            foot_pos_body_yaw = torch.stack(
                (
                    cos_yaw * foot_rel_x + sin_yaw * foot_rel_y,
                    -sin_yaw * foot_rel_x + cos_yaw * foot_rel_y,
                    foot_pos_w[..., 2] - root_pos_w[:, 2].unsqueeze(1),
                ),
                dim=-1,
            )
            nearest_ray_body_yaw = torch.stack(
                (
                    cos_yaw * ray_rel_x + sin_yaw * ray_rel_y,
                    -sin_yaw * ray_rel_x + cos_yaw * ray_rel_y,
                ),
                dim=-1,
            )
            return {
                "foot_clearance": clearance,
                "foot_speed_xy": speed_xy,
                "foot_height_error": height_error,
                "low_clearance_fraction": torch.mean(low_clearance.to(torch.float32), dim=1),
                "table_i_penalty": torch.sum(height_error * speed_xy, dim=1),
                "foot_pos_local": foot_pos_w - env_origins.unsqueeze(1),
                "foot_pos_body_yaw": foot_pos_body_yaw,
                "nearest_ray_xy_distance": torch.sqrt(
                    torch.gather(foot_to_ray_dist_sq, dim=2, index=nearest_ray_ids.unsqueeze(-1)).squeeze(-1)
                ),
                "nearest_ray_body_yaw": nearest_ray_body_yaw,
                "nearest_terrain_z_local": terrain_z - env_origins[:, 2].unsqueeze(-1),
            }

        def scanner_stats() -> dict[str, torch.Tensor]:
            ray_hits_w = height_scanner.data.ray_hits_w
            root_pos_w = robot.data.root_pos_w
            env_origin_z = base_env.scene.env_origins[:, 2].unsqueeze(-1)
            ray_z_local = ray_hits_w[..., 2] - env_origin_z
            _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
            cos_yaw = torch.cos(yaw).unsqueeze(1)
            sin_yaw = torch.sin(yaw).unsqueeze(1)
            rel_x = ray_hits_w[..., 0] - root_pos_w[:, 0].unsqueeze(1)
            rel_y = ray_hits_w[..., 1] - root_pos_w[:, 1].unsqueeze(1)
            ray_x_body = cos_yaw * rel_x + sin_yaw * rel_y
            ray_y_body = -sin_yaw * rel_x + cos_yaw * rel_y
            finite = torch.isfinite(ray_z_local)

            def masked_mean(mask: torch.Tensor) -> torch.Tensor:
                valid = mask & finite
                denom = torch.sum(valid.to(torch.float32), dim=1).clamp_min(1.0)
                values = torch.where(valid, ray_z_local, torch.zeros_like(ray_z_local))
                mean = torch.sum(values, dim=1) / denom
                return torch.where(
                    torch.any(valid, dim=1),
                    mean,
                    torch.full((base_env.num_envs,), float("nan"), dtype=ray_z_local.dtype, device=ray_z_local.device),
                )

            front_mask = ray_x_body >= 0.25
            far_front_mask = ray_x_body >= 0.55
            rear_mask = ray_x_body <= -0.25
            center_mask = (torch.abs(ray_x_body) <= 0.15) & (torch.abs(ray_y_body) <= 0.15)
            left_mask = ray_y_body >= 0.25
            right_mask = ray_y_body <= -0.25
            ray_z_front = masked_mean(front_mask)
            ray_z_far_front = masked_mean(far_front_mask)
            ray_z_rear = masked_mean(rear_mask)
            ray_z_center = masked_mean(center_mask)
            return {
                "ray_z_mean": torch.mean(ray_z_local, dim=1),
                "ray_z_min": torch.min(ray_z_local, dim=1).values,
                "ray_z_max": torch.max(ray_z_local, dim=1).values,
                "ray_z_std": torch.std(ray_z_local, dim=1, unbiased=False),
                "ray_z_front": ray_z_front,
                "ray_z_far_front": ray_z_far_front,
                "ray_z_rear": ray_z_rear,
                "ray_z_center": ray_z_center,
                "ray_z_left": masked_mean(left_mask),
                "ray_z_right": masked_mean(right_mask),
                "ray_front_minus_rear": ray_z_front - ray_z_rear,
                "ray_far_front_minus_center": ray_z_far_front - ray_z_center,
                "ray_x_body_min": torch.min(ray_x_body, dim=1).values,
                "ray_x_body_max": torch.max(ray_x_body, dim=1).values,
                "ray_y_body_min": torch.min(ray_y_body, dim=1).values,
                "ray_y_body_max": torch.max(ray_y_body, dim=1).values,
                "finite_fraction": torch.mean(torch.isfinite(ray_z_local).to(torch.float32), dim=1),
            }

        def make_snapshot(actions: torch.Tensor, cenet_velocity: torch.Tensor | None) -> dict[str, torch.Tensor]:
            local_root = robot.data.root_pos_w - base_env.scene.env_origins
            roll, pitch, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
            foot = foot_terrain_stats()
            scan = scanner_stats()
            joint_limit_sum, joint_limit_max = joint_limit_stats()
            root_lin_vel_b = robot.data.root_lin_vel_b[:, :3]
            action_abs = torch.abs(actions)
            action_gt1 = action_abs > 1.0
            pending_target = current_joint_target(actions)
            pending_delta = pending_target - robot.data.default_joint_pos
            pending_target_error = pending_target - robot.data.joint_pos
            last_target = robot.data.joint_pos_target
            last_target_error = last_target - robot.data.joint_pos
            computed_torque = robot.data.computed_torque
            applied_torque = robot.data.applied_torque
            effort_limit = robot.data.joint_effort_limits
            torque_clip_abs = torch.clamp(torch.abs(computed_torque) - torch.abs(applied_torque), min=0.0)
            torque_clipped = torque_clip_abs > 1.0e-3
            effort_utilization = torch.abs(applied_torque) / torch.clamp(effort_limit, min=eps)
            velocity_error = (
                torch.linalg.norm(cenet_velocity[:, :2] - root_lin_vel_b[:, :2], dim=1)
                if cenet_velocity is not None
                else torch.full((base_env.num_envs,), float("nan"), device=base_env.device)
            )
            return {
                "local_root": local_root.detach().clone(),
                "rpy": torch.stack((roll, pitch, yaw), dim=-1).detach().clone(),
                "root_lin_vel_b": root_lin_vel_b.detach().clone(),
                "cenet_velocity": (
                    cenet_velocity.detach().clone()
                    if cenet_velocity is not None
                    else torch.full((base_env.num_envs, 3), float("nan"), device=base_env.device)
                ),
                "cenet_velocity_xy_error": velocity_error.detach().clone(),
                "raw_action": actions.detach().clone(),
                "action_abs_mean": torch.mean(action_abs, dim=1).detach().clone(),
                "action_abs_max": torch.max(action_abs, dim=1).values.detach().clone(),
                "action_gt1_fraction": torch.mean(action_gt1.to(torch.float32), dim=1).detach().clone(),
                "pending_joint_target": pending_target.detach().clone(),
                "pending_delta": pending_delta.detach().clone(),
                "pending_delta_abs_max": torch.max(torch.abs(pending_delta), dim=1).values.detach().clone(),
                "pending_target_error": pending_target_error.detach().clone(),
                "pending_target_error_abs_max": torch.max(torch.abs(pending_target_error), dim=1).values.detach().clone(),
                "last_joint_target": last_target.detach().clone(),
                "last_target_error": last_target_error.detach().clone(),
                "last_target_error_abs_max": torch.max(torch.abs(last_target_error), dim=1).values.detach().clone(),
                "computed_torque": computed_torque.detach().clone(),
                "applied_torque": applied_torque.detach().clone(),
                "effort_limit": effort_limit.detach().clone(),
                "torque_clip_abs": torque_clip_abs.detach().clone(),
                "torque_clip_fraction": torch.mean(torque_clipped.to(torch.float32), dim=1).detach().clone(),
                "effort_utilization": effort_utilization.detach().clone(),
                "effort_utilization_abs_max": torch.max(effort_utilization, dim=1).values.detach().clone(),
                "joint_pos": robot.data.joint_pos.detach().clone(),
                "joint_vel": robot.data.joint_vel.detach().clone(),
                "joint_limit_sum": joint_limit_sum.detach().clone(),
                "joint_limit_max": joint_limit_max.detach().clone(),
                "terrain_level": getattr(terrain, "terrain_levels", torch.full((base_env.num_envs,), -1, device=base_env.device)).detach().clone(),
                "terrain_type": getattr(terrain, "terrain_types", torch.full((base_env.num_envs,), -1, device=base_env.device)).detach().clone(),
                **{name: value.detach().clone() for name, value in foot.items()},
                **{name: value.detach().clone() for name, value in scan.items()},
            }

        first_done_step = torch.full((base_env.num_envs,), -1, dtype=torch.int64, device=base_env.device)
        done_count = torch.zeros(base_env.num_envs, dtype=torch.int64, device=base_env.device)
        first_done_snapshot: dict[str, torch.Tensor] | None = None
        first_done_mask_record = torch.zeros(base_env.num_envs, dtype=torch.bool, device=base_env.device)
        last_snapshot: dict[str, torch.Tensor] | None = None

        if args.fixed_reset_local_x is not None:
            original_reset_idx = base_env._reset_idx

            def fixed_reset_idx(env_ids):
                result = original_reset_idx(env_ids)
                apply_fixed_reset(env_ids)
                return result

            base_env._reset_idx = fixed_reset_idx
            apply_fixed_reset()

        with torch.inference_mode():
            for step in range(args.steps):
                command[:] = fixed_command
                obs = env.get_observations().to(agent_cfg.device)
                actions = policy_nn.compute_action_mean(obs, deterministic_cenet=True)
                cenet_output = getattr(policy_nn, "_last_cenet_output", None)
                cenet_velocity = None if cenet_output is None else cenet_output.velocity.to(base_env.device)
                pre_step_snapshot = make_snapshot(actions.to(base_env.device), cenet_velocity)
                _, _, dones, _ = env.step(actions.to(env.device))
                done_flat = dones.to(dtype=torch.bool).flatten()
                command[:] = fixed_command
                policy_nn.reset(done_flat)

                first_mask = done_flat & (first_done_step < 0)
                if first_mask.any():
                    if first_done_snapshot is None:
                        first_done_snapshot = {
                            key: torch.empty_like(value) for key, value in pre_step_snapshot.items()
                        }
                    for key, value in pre_step_snapshot.items():
                        first_done_snapshot[key][first_mask] = value[first_mask]
                    first_done_step[first_mask] = step + 1
                    first_done_mask_record |= first_mask
                done_count += done_flat.to(torch.int64)
                last_snapshot = pre_step_snapshot

        if first_done_snapshot is None:
            first_done_snapshot = {} if last_snapshot is None else {key: value.clone() for key, value in last_snapshot.items()}

        if last_snapshot is None:
            raise RuntimeError("No rollout snapshots were collected")

        failed_mask = done_count > 0
        success_mask = ~failed_mask

        def tensor_mean(values: torch.Tensor, mask: torch.Tensor | None = None) -> float | None:
            if mask is not None:
                if int(mask.sum().item()) == 0:
                    return None
                values = values[mask]
            return _round_float(torch.mean(values.to(torch.float32)).item())

        def tensor_std(values: torch.Tensor, mask: torch.Tensor | None = None) -> float | None:
            if mask is not None:
                if int(mask.sum().item()) == 0:
                    return None
                values = values[mask]
            return _round_float(torch.std(values.to(torch.float32), unbiased=False).item())

        def summarize_snapshot(snapshot: dict[str, torch.Tensor], mask: torch.Tensor) -> dict:
            if int(mask.sum().item()) == 0:
                return {"count": 0}
            foot_clearance = snapshot["foot_clearance"][mask]
            foot_speed = snapshot["foot_speed_xy"][mask]
            foot_height_error = snapshot["foot_height_error"][mask]
            local_root = snapshot["local_root"][mask]
            root_vel = snapshot["root_lin_vel_b"][mask]
            cenet_vel = snapshot["cenet_velocity"][mask]
            return {
                "count": int(mask.sum().item()),
                "local_root_mean": _round_list(torch.mean(local_root, dim=0).detach().cpu().tolist()),
                "base_vx_mean": tensor_mean(root_vel[:, 0]),
                "base_vx_std": tensor_std(root_vel[:, 0]),
                "base_height_local_mean": tensor_mean(local_root[:, 2]),
                "base_height_relative_mean": tensor_mean(
                    snapshot["local_root"][:, 2] - snapshot["ray_z_mean"], mask
                ),
                "pitch_mean": tensor_mean(snapshot["rpy"][:, 1], mask),
                "roll_abs_mean": tensor_mean(torch.abs(snapshot["rpy"][:, 0]), mask),
                "low_clearance_fraction_mean": tensor_mean(snapshot["low_clearance_fraction"], mask),
                "table_i_penalty_mean": tensor_mean(snapshot["table_i_penalty"], mask),
                "foot_clearance_mean_by_foot": _round_list(torch.mean(foot_clearance, dim=0).detach().cpu().tolist()),
                "foot_clearance_min_by_foot": _round_list(torch.min(foot_clearance, dim=0).values.detach().cpu().tolist()),
                "foot_speed_xy_mean_by_foot": _round_list(torch.mean(foot_speed, dim=0).detach().cpu().tolist()),
                "foot_height_error_mean_by_foot": _round_list(torch.mean(foot_height_error, dim=0).detach().cpu().tolist()),
                "nearest_ray_xy_distance_mean_by_foot": _round_list(
                    torch.mean(snapshot["nearest_ray_xy_distance"][mask], dim=0).detach().cpu().tolist()
                ),
                "ray_z_mean": tensor_mean(snapshot["ray_z_mean"], mask),
                "ray_z_std_mean": tensor_mean(snapshot["ray_z_std"], mask),
                "ray_z_span_mean": tensor_mean(snapshot["ray_z_max"] - snapshot["ray_z_min"], mask),
                "ray_z_front_mean": tensor_mean(snapshot["ray_z_front"], mask),
                "ray_z_far_front_mean": tensor_mean(snapshot["ray_z_far_front"], mask),
                "ray_z_rear_mean": tensor_mean(snapshot["ray_z_rear"], mask),
                "ray_z_center_mean": tensor_mean(snapshot["ray_z_center"], mask),
                "ray_front_minus_rear_mean": tensor_mean(snapshot["ray_front_minus_rear"], mask),
                "ray_far_front_minus_center_mean": tensor_mean(snapshot["ray_far_front_minus_center"], mask),
                "finite_fraction_mean": tensor_mean(snapshot["finite_fraction"], mask),
                "action_abs_mean": tensor_mean(snapshot["action_abs_mean"], mask),
                "action_abs_max_mean": tensor_mean(snapshot["action_abs_max"], mask),
                "action_gt1_fraction_mean": tensor_mean(snapshot["action_gt1_fraction"], mask),
                "pending_delta_abs_max_mean": tensor_mean(snapshot["pending_delta_abs_max"], mask),
                "pending_target_error_abs_max_mean": tensor_mean(snapshot["pending_target_error_abs_max"], mask),
                "last_target_error_abs_max_mean": tensor_mean(snapshot["last_target_error_abs_max"], mask),
                "computed_torque_abs_max_mean": tensor_mean(torch.max(torch.abs(snapshot["computed_torque"]), dim=1).values, mask),
                "applied_torque_abs_max_mean": tensor_mean(torch.max(torch.abs(snapshot["applied_torque"]), dim=1).values, mask),
                "torque_clip_fraction_mean": tensor_mean(snapshot["torque_clip_fraction"], mask),
                "torque_clip_abs_max_mean": tensor_mean(torch.max(snapshot["torque_clip_abs"], dim=1).values, mask),
                "effort_utilization_abs_max_mean": tensor_mean(snapshot["effort_utilization_abs_max"], mask),
                "pending_target_error_mean_by_joint": {
                    name: _round_float(value)
                    for name, value in zip(
                        joint_names,
                        torch.mean(torch.abs(snapshot["pending_target_error"][mask]), dim=0).detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "computed_torque_abs_mean_by_joint": {
                    name: _round_float(value)
                    for name, value in zip(
                        joint_names,
                        torch.mean(torch.abs(snapshot["computed_torque"][mask]), dim=0).detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "torque_clip_fraction_by_joint": {
                    name: _round_float(value)
                    for name, value in zip(
                        joint_names,
                        torch.mean((snapshot["torque_clip_abs"][mask] > 1.0e-3).to(torch.float32), dim=0)
                        .detach()
                        .cpu()
                        .tolist(),
                        strict=True,
                    )
                },
                "joint_limit_sum_mean": tensor_mean(snapshot["joint_limit_sum"], mask),
                "joint_limit_max_mean": tensor_mean(snapshot["joint_limit_max"], mask),
                "cenet_velocity_mean": _round_list(torch.mean(cenet_vel, dim=0).detach().cpu().tolist()),
                "cenet_velocity_xy_error_mean": tensor_mean(snapshot["cenet_velocity_xy_error"], mask),
            }

        failure_rows = []
        failure_env_ids = torch.nonzero(failed_mask, as_tuple=False).flatten()
        for env_id_tensor in failure_env_ids[: args.max_failure_reports]:
            env_id = int(env_id_tensor.item())
            snap = first_done_snapshot
            row = {
                "env": env_id,
                "done_count": int(done_count[env_id].item()),
                "first_done_step": int(first_done_step[env_id].item()),
                "terrain_level": int(snap["terrain_level"][env_id].item()),
                "terrain_type": int(snap["terrain_type"][env_id].item()),
                "local_root": _round_list(snap["local_root"][env_id].detach().cpu().tolist()),
                "rpy": _round_list(snap["rpy"][env_id].detach().cpu().tolist()),
                "root_lin_vel_b": _round_list(snap["root_lin_vel_b"][env_id].detach().cpu().tolist()),
                "cenet_velocity": _round_list(snap["cenet_velocity"][env_id].detach().cpu().tolist()),
                "cenet_velocity_xy_error": _round_float(snap["cenet_velocity_xy_error"][env_id].item()),
                "low_clearance_fraction": _round_float(snap["low_clearance_fraction"][env_id].item()),
                "foot_clearance_by_foot": {
                    name: _round_float(value)
                    for name, value in zip(
                        foot_body_names,
                        snap["foot_clearance"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "foot_pos_local_by_foot": {
                    name: _round_list(values)
                    for name, values in zip(
                        foot_body_names,
                        snap["foot_pos_local"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "foot_pos_body_yaw_by_foot": {
                    name: _round_list(values)
                    for name, values in zip(
                        foot_body_names,
                        snap["foot_pos_body_yaw"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "nearest_ray_xy_distance_by_foot": {
                    name: _round_float(value)
                    for name, value in zip(
                        foot_body_names,
                        snap["nearest_ray_xy_distance"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "nearest_ray_body_yaw_by_foot": {
                    name: _round_list(values)
                    for name, values in zip(
                        foot_body_names,
                        snap["nearest_ray_body_yaw"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "nearest_terrain_z_local_by_foot": {
                    name: _round_float(value)
                    for name, value in zip(
                        foot_body_names,
                        snap["nearest_terrain_z_local"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "action_abs_max": _round_float(snap["action_abs_max"][env_id].item()),
                "action_gt1_fraction": _round_float(snap["action_gt1_fraction"][env_id].item()),
                "raw_action": {
                    name: _round_float(value)
                    for name, value in zip(joint_names, snap["raw_action"][env_id].detach().cpu().tolist(), strict=True)
                },
                "pending_joint_target": {
                    name: _round_float(value)
                    for name, value in zip(
                        joint_names,
                        snap["pending_joint_target"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "pending_target_error": {
                    name: _round_float(value)
                    for name, value in zip(
                        joint_names,
                        snap["pending_target_error"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "last_joint_target": {
                    name: _round_float(value)
                    for name, value in zip(
                        joint_names,
                        snap["last_joint_target"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "joint_pos": {
                    name: _round_float(value)
                    for name, value in zip(joint_names, snap["joint_pos"][env_id].detach().cpu().tolist(), strict=True)
                },
                "computed_torque": {
                    name: _round_float(value)
                    for name, value in zip(
                        joint_names,
                        snap["computed_torque"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "applied_torque": {
                    name: _round_float(value)
                    for name, value in zip(
                        joint_names,
                        snap["applied_torque"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "torque_clip_abs": {
                    name: _round_float(value)
                    for name, value in zip(
                        joint_names,
                        snap["torque_clip_abs"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "effort_utilization": {
                    name: _round_float(value)
                    for name, value in zip(
                        joint_names,
                        snap["effort_utilization"][env_id].detach().cpu().tolist(),
                        strict=True,
                    )
                },
                "joint_limit_sum": _round_float(snap["joint_limit_sum"][env_id].item()),
                "joint_limit_max": _round_float(snap["joint_limit_max"][env_id].item()),
                "ray_z_mean": _round_float(snap["ray_z_mean"][env_id].item()),
                "ray_z_span": _round_float((snap["ray_z_max"][env_id] - snap["ray_z_min"][env_id]).item()),
                "ray_z_front": _round_float(snap["ray_z_front"][env_id].item()),
                "ray_z_far_front": _round_float(snap["ray_z_far_front"][env_id].item()),
                "ray_z_rear": _round_float(snap["ray_z_rear"][env_id].item()),
                "ray_z_center": _round_float(snap["ray_z_center"][env_id].item()),
                "ray_front_minus_rear": _round_float(snap["ray_front_minus_rear"][env_id].item()),
                "ray_far_front_minus_center": _round_float(snap["ray_far_front_minus_center"][env_id].item()),
                "ray_body_x_range": _round_list(
                    [snap["ray_x_body_min"][env_id].item(), snap["ray_x_body_max"][env_id].item()]
                ),
                "ray_body_y_range": _round_list(
                    [snap["ray_y_body_min"][env_id].item(), snap["ray_y_body_max"][env_id].item()]
                ),
            }
            failure_rows.append(row)

        result = {
            "task": args.task,
            "checkpoint": args.checkpoint,
            "num_envs": base_env.num_envs,
            "steps": args.steps,
            "seed": args.seed,
            "command": [args.command_x, args.command_y, args.command_yaw],
            "terrain_types": list(getattr(terrain_generator, "sub_terrains", {}).keys()) if terrain_generator else None,
            "terrain_difficulty_range": getattr(terrain_generator, "difficulty_range", None),
            "fixed_reset": {
                "local_x": args.fixed_reset_local_x,
                "local_y": args.fixed_reset_local_y,
                "yaw_deg": args.fixed_reset_yaw_deg,
                "base_height": args.fixed_reset_base_height,
            }
            if args.fixed_reset_local_x is not None
            else None,
            "joint_names": joint_names,
            "done": {
                "envs_with_done": int(failed_mask.sum().item()),
                "done_rate_per_step_env": _round_float(done_count.sum().item() / (base_env.num_envs * args.steps)),
                "first_done_step_mean": tensor_mean(first_done_step.to(torch.float32), failed_mask),
            },
            "failed_first_done_summary": summarize_snapshot(first_done_snapshot, failed_mask),
            "success_last_step_summary": summarize_snapshot(last_snapshot, success_mask),
            "failure_reports": failure_rows,
        }
        if args.output:
            Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    finally:
        if env is not None:
            env.close()
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
