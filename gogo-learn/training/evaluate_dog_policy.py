#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path("/home/cb/IsaacLab")
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

from isaaclab.app import AppLauncher

import cli_args
from gogo_learn.joint_recording import JointTorqueVelocityCsvRecorder, parse_env_id_list
from training.isaaclab_train import _gogo_install_a1_motor_latency_model, _gogo_verify_a1_motor_runtime, _is_gogo_a1_motor_task


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the Gogo dog policy with fixed velocity commands.")
    parser.add_argument("--task", default="Gogo-Dog-Servo-Flat-Fast-Elegant-v1")
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--command_x", type=float, default=0.25)
    parser.add_argument("--command_y", type=float, default=0.0)
    parser.add_argument("--command_yaw", type=float, default=0.0)
    parser.add_argument("--sample_actions", action="store_true")
    parser.add_argument("--nominal_dynamics", action="store_true")
    parser.add_argument(
        "--disturbance_start_after_s",
        type=float,
        default=None,
        help="Override PACE body/foot disturbance start time when the selected task has those events.",
    )
    parser.add_argument(
        "--disturbance_interval_s",
        type=float,
        default=None,
        help="Use a fixed interval for PACE body/foot disturbance events when present.",
    )
    parser.add_argument("--record_output", type=Path, default=None, help="Optional CSV path for joint velocity/torque telemetry.")
    parser.add_argument(
        "--record_envs",
        default="all",
        help="Comma-separated env ids, 'all', or 'first' for --record_output. Default records all envs.",
    )
    parser.add_argument("--record_every", type=int, default=1, help="Write one telemetry row every N env steps.")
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
        from isaaclab_ext.a1_locomotion.env_cfg import A1_PACE_FOOT_BODY_ORDER, DOG_JOINT_ORDER
        from isaaclab_ext.a1_locomotion.pace_actuator_cfg import A1_PACE_JOINT_ORDER

        if not args.checkpoint:
            raise ValueError("--checkpoint is required")

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        if args.seed is not None:
            env_cfg.seed = args.seed
        if args.nominal_dynamics and getattr(env_cfg, "events", None) is not None:
            events_cfg = env_cfg.events
            if getattr(events_cfg, "actuator_gains", None) is not None:
                events_cfg.actuator_gains = None
            if getattr(events_cfg, "joint_parameters", None) is not None:
                events_cfg.joint_parameters = None
            if getattr(events_cfg, "add_base_mass", None) is not None:
                events_cfg.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
            if getattr(events_cfg, "physics_material", None) is not None:
                events_cfg.physics_material.params["static_friction_range"] = (0.8, 0.8)
                events_cfg.physics_material.params["dynamic_friction_range"] = (0.6, 0.6)
                events_cfg.physics_material.params["restitution_range"] = (0.0, 0.0)
        if getattr(env_cfg, "events", None) is not None:
            events_cfg = env_cfg.events
            for event_name in ("pace_body_impact", "pace_foot_resistance"):
                event_cfg = getattr(events_cfg, event_name, None)
                if event_cfg is None:
                    continue
                if args.disturbance_start_after_s is not None:
                    event_cfg.params["start_after_s"] = float(args.disturbance_start_after_s)
                if args.disturbance_interval_s is not None:
                    interval_s = float(args.disturbance_interval_s)
                    event_cfg.interval_range_s = (interval_s, interval_s)

        agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, args)
        env = gym.make(args.task, cfg=env_cfg)
        if _is_gogo_a1_motor_task(args.task):
            if str(args.task or "").startswith("Gogo-A1-PACE"):
                os.environ.setdefault("GOGO_A1_MAX_COMMAND_DELAY_MS", os.environ.get("A1_PACE_COMMAND_DELAY_MS", "7.0"))
                os.environ.setdefault("GOGO_A1_MAX_SENSOR_DELAY_MS", os.environ.get("A1_PACE_SENSOR_DELAY_MS", "0.0"))
            _gogo_verify_a1_motor_runtime(env, args.task)
            _gogo_install_a1_motor_latency_model(env)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        policy_nn = runner.alg.policy

        base_env = env.unwrapped
        robot = base_env.scene["robot"]
        action_term = base_env.action_manager.get_term("joint_pos")
        action_joint_names = list(getattr(action_term, "_joint_names", []))
        if str(args.task or "").startswith("Gogo-A1-PACE"):
            joint_order = list(A1_PACE_JOINT_ORDER)
            foot_order = list(A1_PACE_FOOT_BODY_ORDER)
        else:
            joint_order = DOG_JOINT_ORDER
            foot_order = ["fl_foot", "fr_foot", "rl_foot", "rr_foot"]
        joint_ids, joint_names = robot.find_joints(joint_order, preserve_order=True)
        foot_body_ids, foot_body_names = robot.find_bodies(foot_order, preserve_order=True)
        if list(joint_names) != joint_order:
            raise RuntimeError(f"unexpected joint order: {joint_names}")
        recorder = None
        if args.record_output is not None:
            record_env_ids = parse_env_id_list(args.record_envs, base_env.num_envs)
            recorder = JointTorqueVelocityCsvRecorder(
                args.record_output,
                joint_ids=joint_ids,
                joint_names=joint_names,
                env_ids=record_env_ids,
                record_every=args.record_every,
                include_computed_torque=True,
            )
            print(
                f"[DOG_EVAL] recording joint telemetry output={recorder.path} env_ids={record_env_ids} "
                f"record_every={recorder.record_every}",
                flush=True,
            )
        command = base_env.command_manager.get_command("base_velocity")
        fixed_command = torch.tensor(
            [args.command_x, args.command_y, args.command_yaw],
            dtype=command.dtype,
            device=command.device,
        )
        command[:] = fixed_command

        start_pos = robot.data.root_pos_w[:, :2].clone()
        _, _, start_yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
        done_count = torch.zeros(base_env.num_envs, dtype=torch.int64, device=base_env.device)

        body_lin_vel = []
        world_lin_vel = []
        body_ang_vel = []
        root_rpy = []
        root_height = []
        joint_vel = []
        joint_pos = []
        joint_target = []
        foot_height = []
        foot_planar_vel = []
        actions_signed = []
        actions_abs = []
        rewards_all = []

        try:
            with torch.inference_mode():
                for step in range(args.steps):
                    command[:] = fixed_command
                    obs = env.get_observations().to(agent_cfg.device)
                    actions = policy_nn.act(obs) if args.sample_actions else policy(obs)
                    _, rewards, dones, _ = env.step(actions.to(env.device))
                    command[:] = fixed_command
                    done_flat = dones.to(dtype=torch.bool).flatten()
                    policy_nn.reset(done_flat)
                    done_count += done_flat.to(dtype=torch.int64)

                    if recorder is not None:
                        recorder.record(step, robot, time_s=(step + 1) * base_env.step_dt)

                    body_lin_vel.append(robot.data.root_lin_vel_b[:, :3].detach().clone())
                    world_lin_vel.append(robot.data.root_lin_vel_w[:, :3].detach().clone())
                    body_ang_vel.append(robot.data.root_ang_vel_b[:, :3].detach().clone())
                    root_rpy.append(torch.stack(math_utils.euler_xyz_from_quat(robot.data.root_quat_w), dim=1).detach().clone())
                    root_height.append((robot.data.root_pos_w[:, 2] - base_env.scene.env_origins[:, 2]).detach().clone())
                    joint_vel.append(robot.data.joint_vel[:, joint_ids].detach().clone())
                    joint_pos.append(robot.data.joint_pos[:, joint_ids].detach().clone())
                    joint_target.append(robot.data.joint_pos_target[:, joint_ids].detach().clone())
                    foot_pos_w = robot.data.body_pos_w[:, foot_body_ids, :]
                    foot_vel_w = robot.data.body_lin_vel_w[:, foot_body_ids, :]
                    foot_height.append((foot_pos_w[:, :, 2] - base_env.scene.env_origins[:, 2].unsqueeze(1)).detach().clone())
                    foot_planar_vel.append(torch.linalg.norm(foot_vel_w[:, :, :2], dim=-1).detach().clone())
                    actions_signed.append(actions.detach().clone())
                    actions_abs.append(torch.abs(actions).detach().clone())
                    rewards_all.append(rewards.detach().clone())
        finally:
            if recorder is not None:
                recorder.close()

        body_lin_vel_t = torch.stack(body_lin_vel)
        world_lin_vel_t = torch.stack(world_lin_vel)
        body_ang_vel_t = torch.stack(body_ang_vel)
        root_rpy_t = torch.stack(root_rpy)
        root_height_t = torch.stack(root_height)
        joint_vel_t = torch.stack(joint_vel)
        joint_pos_t = torch.stack(joint_pos)
        joint_target_t = torch.stack(joint_target)
        foot_height_t = torch.stack(foot_height)
        foot_clearance_t = foot_height_t - 0.012
        foot_planar_vel_t = torch.stack(foot_planar_vel)
        actions_signed_t = torch.stack(actions_signed)
        actions_abs_t = torch.stack(actions_abs)
        rewards_t = torch.stack(rewards_all)

        sample_start = min(max(args.warmup_steps, 0), max(args.steps - 1, 0))
        sample_slice = slice(sample_start, None)
        final_pos = robot.data.root_pos_w[:, :2]
        _, _, final_yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
        yaw_delta = torch.atan2(torch.sin(final_yaw - start_yaw), torch.cos(final_yaw - start_yaw))
        displacement = final_pos - start_pos
        seconds = args.steps * base_env.step_dt

        def mean_std(values: torch.Tensor) -> tuple[float, float]:
            return float(values.mean().item()), float(values.std(unbiased=False).item())

        def rounded_pair(values: torch.Tensor) -> tuple[float, float]:
            mean, std = mean_std(values)
            return round(mean, 4), round(std, 4)

        def rounded_by_foot(values: torch.Tensor) -> list[float]:
            return [round(float(value), 4) for value in values.detach().cpu().tolist()]

        def temporal_delta_rms(values: torch.Tensor) -> float:
            data = values[sample_slice]
            if data.shape[0] < 2:
                return 0.0
            delta = data[1:] - data[:-1]
            return round(float(torch.sqrt(torch.mean(torch.square(delta))).item()), 4)

        def temporal_jerk_rms(values: torch.Tensor) -> float:
            data = values[sample_slice]
            if data.shape[0] < 3:
                return 0.0
            jerk = data[2:] - 2.0 * data[1:-1] + data[:-2]
            return round(float(torch.sqrt(torch.mean(torch.square(jerk))).item()), 4)

        def pace_leg_vectors(values: torch.Tensor) -> torch.Tensor:
            return torch.stack(
                (
                    values[..., [0, 4, 8]],
                    values[..., [1, 5, 9]],
                    values[..., [2, 6, 10]],
                    values[..., [3, 7, 11]],
                ),
                dim=-2,
            )

        def pace_symmetry_error(values: torch.Tensor) -> float:
            if values.shape[-1] != 12:
                return 0.0
            legs = pace_leg_vectors(values)
            mirror_sign = torch.tensor([-1.0, 1.0, 1.0], dtype=values.dtype, device=values.device)
            fl, fr, rl, rr = legs.unbind(dim=-2)
            error = (
                torch.sum(torch.square(fl - mirror_sign * fr), dim=-1)
                + torch.sum(torch.square(rl - mirror_sign * rr), dim=-1)
            )
            return round(float(torch.mean(torch.sqrt(torch.clamp(error, min=0.0))).item()), 4)

        def pace_hip_mirror_error(values: torch.Tensor) -> float:
            if values.shape[-1] != 12:
                return 0.0
            error = 0.5 * (torch.abs(values[..., 0] + values[..., 1]) + torch.abs(values[..., 2] + values[..., 3]))
            return round(float(torch.mean(error).item()), 4)

        foot_clearance_flat = foot_clearance_t[sample_slice].reshape(-1, foot_clearance_t.shape[-1])
        foot_planar_vel_flat = foot_planar_vel_t[sample_slice].reshape(-1, foot_planar_vel_t.shape[-1])
        moving_foot_mask = foot_planar_vel_flat > 0.08
        low_moving_foot_mask_10mm = moving_foot_mask & (foot_clearance_flat < 0.010)
        low_moving_foot_mask_20mm = moving_foot_mask & (foot_clearance_flat < 0.020)
        moving_denominator = torch.clamp(torch.sum(moving_foot_mask.to(torch.float32), dim=0), min=1.0)

        body_vx_mean, body_vx_std = rounded_pair(body_lin_vel_t[sample_slice, :, 0])
        body_vy_mean, body_vy_std = rounded_pair(body_lin_vel_t[sample_slice, :, 1])
        world_vx_mean, world_vx_std = rounded_pair(world_lin_vel_t[sample_slice, :, 0])
        world_vy_mean, world_vy_std = rounded_pair(world_lin_vel_t[sample_slice, :, 1])
        yaw_rate_mean, yaw_rate_std = rounded_pair(body_ang_vel_t[sample_slice, :, 2])
        roll_mean, roll_std = rounded_pair(root_rpy_t[sample_slice, :, 0])
        pitch_mean, pitch_std = rounded_pair(root_rpy_t[sample_slice, :, 1])
        root_height_mean, root_height_std = rounded_pair(root_height_t[sample_slice])
        joint_vel_abs_mean, joint_vel_abs_std = rounded_pair(torch.abs(joint_vel_t[sample_slice]))
        joint_vel_rms = round(float(torch.sqrt(torch.mean(torch.square(joint_vel_t[sample_slice]))).item()), 4)
        joint_pos_mean_by_joint = [
            round(float(value), 4) for value in torch.mean(joint_pos_t[sample_slice], dim=(0, 1)).detach().cpu().tolist()
        ]
        joint_default_pos_by_joint = [
            round(float(value), 4) for value in robot.data.default_joint_pos[0, joint_ids].detach().cpu().tolist()
        ]
        joint_pos_delta_mean_by_joint = [
            round(float(value), 4)
            for value in torch.mean(
                joint_pos_t[sample_slice] - robot.data.default_joint_pos[:, joint_ids].unsqueeze(0),
                dim=(0, 1),
            )
            .detach()
            .cpu()
            .tolist()
        ]
        joint_target_mean_by_joint = [
            round(float(value), 4) for value in torch.mean(joint_target_t[sample_slice], dim=(0, 1)).detach().cpu().tolist()
        ]
        joint_target_delta_mean_by_joint = [
            round(float(value), 4)
            for value in torch.mean(
                joint_target_t[sample_slice] - robot.data.default_joint_pos[:, joint_ids].unsqueeze(0),
                dim=(0, 1),
            )
            .detach()
            .cpu()
            .tolist()
        ]
        joint_vel_abs_mean_by_joint = [
            round(float(value), 4)
            for value in torch.mean(torch.abs(joint_vel_t[sample_slice]), dim=(0, 1)).detach().cpu().tolist()
        ]
        foot_height_mean_by_foot = rounded_by_foot(torch.mean(foot_height_t[sample_slice], dim=(0, 1)))
        foot_clearance_mean_by_foot = rounded_by_foot(torch.mean(foot_clearance_t[sample_slice], dim=(0, 1)))
        foot_clearance_min_by_foot = rounded_by_foot(torch.amin(foot_clearance_t[sample_slice], dim=(0, 1)))
        foot_clearance_p90_by_foot = rounded_by_foot(torch.quantile(foot_clearance_flat, 0.90, dim=0))
        foot_clearance_max_by_foot = rounded_by_foot(torch.amax(foot_clearance_flat, dim=0))
        foot_clearance_frac_above_10mm_by_foot = rounded_by_foot(torch.mean((foot_clearance_flat > 0.010).float(), dim=0))
        foot_clearance_frac_above_20mm_by_foot = rounded_by_foot(torch.mean((foot_clearance_flat > 0.020).float(), dim=0))
        moving_foot_low_clearance_frac_10mm_by_foot = rounded_by_foot(
            torch.sum(low_moving_foot_mask_10mm.float(), dim=0) / moving_denominator
        )
        moving_foot_low_clearance_frac_20mm_by_foot = rounded_by_foot(
            torch.sum(low_moving_foot_mask_20mm.float(), dim=0) / moving_denominator
        )
        foot_planar_vel_mean_by_foot = rounded_by_foot(torch.mean(foot_planar_vel_t[sample_slice], dim=(0, 1)))
        dx_mean, dx_std = rounded_pair(displacement[:, 0])
        dy_mean, dy_std = rounded_pair(displacement[:, 1])
        yaw_delta_mean, yaw_delta_std = rounded_pair(yaw_delta)
        reward_mean, reward_std = rounded_pair(rewards_t[sample_slice])
        action_abs_mean, action_abs_std = rounded_pair(actions_abs_t[sample_slice])
        action_delta_rms = temporal_delta_rms(actions_signed_t)
        action_jerk_rms = temporal_jerk_rms(actions_signed_t)
        target_delta_rms = temporal_delta_rms(joint_target_t)
        target_jerk_rms = temporal_jerk_rms(joint_target_t)
        default_joint_pos_t = robot.data.default_joint_pos[:, joint_ids].unsqueeze(0)
        is_pace_eval = str(args.task or "").startswith("Gogo-A1-PACE")
        joint_symmetry_error = pace_symmetry_error(joint_pos_t[sample_slice] - default_joint_pos_t) if is_pace_eval else 0.0
        action_symmetry_error = pace_symmetry_error(actions_signed_t[sample_slice]) if is_pace_eval else 0.0
        hip_mirror_error = pace_hip_mirror_error(joint_pos_t[sample_slice]) if is_pace_eval else 0.0
        action_mean_by_action_joint = [
            round(float(value), 4)
            for value in torch.mean(actions_signed_t[sample_slice], dim=(0, 1)).detach().cpu().tolist()
        ]
        action_abs_mean_by_action_joint = [
            round(float(value), 4)
            for value in torch.mean(actions_abs_t[sample_slice], dim=(0, 1)).detach().cpu().tolist()
        ]
        done_rate = float(done_count.sum().item()) / float(args.steps * base_env.num_envs)

        print(
            {
                "task": args.task,
                "checkpoint": args.checkpoint,
                "num_envs": args.num_envs,
                "steps": args.steps,
                "seconds": round(seconds, 3),
                "warmup_steps": sample_start,
                "command": [round(args.command_x, 4), round(args.command_y, 4), round(args.command_yaw, 4)],
                "nominal_dynamics": bool(args.nominal_dynamics),
                "sample_actions": bool(args.sample_actions),
                "disturbance_start_after_s": (
                    None if args.disturbance_start_after_s is None else round(float(args.disturbance_start_after_s), 4)
                ),
                "disturbance_interval_s": (
                    None if args.disturbance_interval_s is None else round(float(args.disturbance_interval_s), 4)
                ),
                "body_vx_mean": body_vx_mean,
                "body_vx_std": body_vx_std,
                "body_vy_mean": body_vy_mean,
                "body_vy_std": body_vy_std,
                "world_vx_mean": world_vx_mean,
                "world_vx_std": world_vx_std,
                "world_vy_mean": world_vy_mean,
                "world_vy_std": world_vy_std,
                "yaw_rate_mean": yaw_rate_mean,
                "yaw_rate_std": yaw_rate_std,
                "roll_mean": roll_mean,
                "roll_std": roll_std,
                "pitch_mean": pitch_mean,
                "pitch_std": pitch_std,
                "root_height_mean": root_height_mean,
                "root_height_std": root_height_std,
                "final_dx_mean": dx_mean,
                "final_dx_std": dx_std,
                "final_dy_mean": dy_mean,
                "final_dy_std": dy_std,
                "final_yaw_delta_mean": yaw_delta_mean,
                "final_yaw_delta_std": yaw_delta_std,
                "reward_mean": reward_mean,
                "reward_std": reward_std,
                "action_abs_mean": action_abs_mean,
                "action_abs_std": action_abs_std,
                "action_delta_rms": action_delta_rms,
                "action_jerk_rms": action_jerk_rms,
                "target_delta_rms": target_delta_rms,
                "target_jerk_rms": target_jerk_rms,
                "hip_mirror_error": hip_mirror_error,
                "joint_symmetry_error": joint_symmetry_error,
                "action_symmetry_error": action_symmetry_error,
                "action_joint_order": action_joint_names,
                "action_mean_by_action_joint": action_mean_by_action_joint,
                "action_abs_mean_by_action_joint": action_abs_mean_by_action_joint,
                "joint_order": list(joint_names),
                "joint_default_pos_by_joint": joint_default_pos_by_joint,
                "joint_pos_mean_by_joint": joint_pos_mean_by_joint,
                "joint_pos_delta_mean_by_joint": joint_pos_delta_mean_by_joint,
                "joint_target_mean_by_joint": joint_target_mean_by_joint,
                "joint_target_delta_mean_by_joint": joint_target_delta_mean_by_joint,
                "joint_vel_abs_mean": joint_vel_abs_mean,
                "joint_vel_abs_std": joint_vel_abs_std,
                "joint_vel_rms": joint_vel_rms,
                "joint_vel_abs_mean_by_joint": joint_vel_abs_mean_by_joint,
                "foot_body_order": list(foot_body_names),
                "foot_height_mean_by_foot": foot_height_mean_by_foot,
                "foot_clearance_mean_by_foot": foot_clearance_mean_by_foot,
                "foot_clearance_min_by_foot": foot_clearance_min_by_foot,
                "foot_clearance_p90_by_foot": foot_clearance_p90_by_foot,
                "foot_clearance_max_by_foot": foot_clearance_max_by_foot,
                "foot_clearance_frac_above_10mm_by_foot": foot_clearance_frac_above_10mm_by_foot,
                "foot_clearance_frac_above_20mm_by_foot": foot_clearance_frac_above_20mm_by_foot,
                "moving_foot_low_clearance_frac_10mm_by_foot": moving_foot_low_clearance_frac_10mm_by_foot,
                "moving_foot_low_clearance_frac_20mm_by_foot": moving_foot_low_clearance_frac_20mm_by_foot,
                "foot_planar_vel_mean_by_foot": foot_planar_vel_mean_by_foot,
                "done_rate_per_step_env": round(done_rate, 6),
                "envs_with_done": int((done_count > 0).sum().item()),
            },
            flush=True,
        )
        return 0
    finally:
        if env is not None:
            env.close()
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
