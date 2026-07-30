#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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

from isaaclab.app import AppLauncher

import cli_args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate A1 PACE re-entry, swing contact, and action smoothness.")
    parser.add_argument("--task", default="Gogo-A1-PACE-Paper-Flat-Speed-Impact-Play-v0")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=0, help="Override schedule length in env steps. 0 uses full schedule.")
    parser.add_argument("--warmup_steps", type=int, default=120)
    parser.add_argument(
        "--schedule",
        default="0.30,0,0,4.0;0,0,0,0.73;0.30,0,0,4.0;0,0,0,0.41;-0.30,0,0,12.0;"
        "0,0,0,0.67;-0.30,0,0,8.0;0,0,0,0.53;0.30,0,0,4.0",
        help="Semicolon-separated vx,vy,wz,duration_s command schedule.",
    )
    parser.add_argument("--command_ramp_s", type=float, default=0.0, help="Ramp between schedule segments over this many seconds.")
    parser.add_argument("--command_threshold", type=float, default=0.05)
    parser.add_argument("--contact_threshold", type=float, default=0.5)
    parser.add_argument("--moving_foot_threshold", type=float, default=0.08)
    parser.add_argument("--low_clearance_m", type=float, default=0.020)
    parser.add_argument("--strict_swing_gate", type=float, default=0.65)
    parser.add_argument("--swing_start_tolerance", type=float, default=0.06)
    parser.add_argument("--swing_end_tolerance", type=float, default=0.04)
    parser.add_argument("--transition_sharpness", type=float, default=45.0)
    parser.add_argument("--reentry_window_s", type=float, default=1.0)
    parser.add_argument("--sample_actions", action="store_true")
    parser.add_argument("--out", type=Path)
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    return parser


def parse_schedule(value: str) -> list[tuple[float, float, float, float]]:
    schedule: list[tuple[float, float, float, float]] = []
    for item in value.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [float(part.strip()) for part in item.split(",")]
        if len(parts) != 4:
            raise ValueError(f"schedule entries must be vx,vy,wz,duration_s, got {item!r}")
        if parts[3] <= 0.0:
            raise ValueError(f"schedule duration must be positive, got {item!r}")
        schedule.append((parts[0], parts[1], parts[2], parts[3]))
    if not schedule:
        raise ValueError("schedule must contain at least one command segment")
    return schedule


def quantile(values, q: float) -> float:
    import torch

    values = values.detach().flatten().to(torch.float32)
    if values.numel() == 0:
        return 0.0
    return float(torch.quantile(values, q).item())


def masked_values(values, mask):
    return values[mask] if mask.any() else values.new_empty((0,), dtype=values.dtype)


def masked_mean(values, mask) -> float:
    import torch

    selected = masked_values(values, mask)
    if selected.numel() == 0:
        return 0.0
    return float(selected.to(torch.float32).mean().item())


def rate(numerator_mask, denominator_mask) -> float:
    import torch

    denom = torch.sum(denominator_mask.to(torch.float32))
    if float(denom.item()) <= 0.0:
        return 0.0
    return float(torch.sum((numerator_mask & denominator_mask).to(torch.float32)).item() / denom.item())


def temporal_delta_rms(values, mask=None) -> float:
    import torch

    if values.shape[0] < 2:
        return 0.0
    delta = values[1:] - values[:-1]
    if mask is not None:
        delta_mask = mask[1:] & mask[:-1]
        if not delta_mask.any():
            return 0.0
        delta = delta[delta_mask]
    return float(torch.sqrt(torch.mean(torch.square(delta))).item())


def temporal_jerk_rms(values, mask=None) -> float:
    import torch

    if values.shape[0] < 3:
        return 0.0
    jerk = values[2:] - 2.0 * values[1:-1] + values[:-2]
    if mask is not None:
        jerk_mask = mask[2:] & mask[1:-1] & mask[:-2]
        if not jerk_mask.any():
            return 0.0
        jerk = jerk[jerk_mask]
    return float(torch.sqrt(torch.mean(torch.square(jerk))).item())


def main() -> int:
    args, hydra_args = build_parser().parse_known_args()
    args.headless = True
    sys.argv = [sys.argv[0]] + hydra_args
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    env = None

    try:
        import gymnasium as gym
        import torch
        import isaaclab.utils.math as math_utils
        from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
        from isaaclab.utils.assets import retrieve_file_path
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.utils import parse_env_cfg
        from rsl_rl.runners import DistillationRunner, OnPolicyRunner

        import isaaclab_ext.a1_locomotion  # noqa: F401
        from isaaclab_ext.a1_locomotion.env_cfg import A1_PACE_FOOT_BODY_ORDER
        from isaaclab_ext.a1_locomotion.mdp import (
            TROT_F_GAIN,
            TROT_F_MAX,
            TROT_F_MIN,
            TROT_FOOT_PHASE_OFFSETS,
            TROT_GATE_SHARPNESS,
        )
        from isaaclab_ext.a1_locomotion.pace_actuator_cfg import A1_PACE_JOINT_ORDER
        from training.isaaclab_train import (
            _gogo_get_joint_pos_action_term,
            _gogo_install_a1_motor_latency_model,
            _gogo_verify_a1_motor_runtime,
            _is_gogo_a1_motor_task,
        )

        if not args.checkpoint:
            raise ValueError("--checkpoint is required")
        schedule = parse_schedule(args.schedule)
        print(
            f"[A1_REENTRY_EVAL] start task={args.task} checkpoint={args.checkpoint} "
            f"num_envs={args.num_envs} schedule_segments={len(schedule)}",
            flush=True,
        )

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        env_cfg.seed = args.seed
        schedule_seconds = sum(segment[3] for segment in schedule)
        estimated_eval_seconds = schedule_seconds + max(args.warmup_steps, 0) * 0.02 + 2.0
        if hasattr(env_cfg, "episode_length_s"):
            env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), estimated_eval_seconds)
        env_cfg.log_dir = str(Path(args.checkpoint).resolve().parent)
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "base_velocity"):
            env_cfg.commands.base_velocity.heading_command = False
            env_cfg.commands.base_velocity.rel_heading_envs = 0.0
            env_cfg.commands.base_velocity.rel_standing_envs = 0.0
            env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)

        agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, args)
        env = gym.make(args.task, cfg=env_cfg)
        if isinstance(env.unwrapped, DirectMARLEnv):
            env = multi_agent_to_single_agent(env)
        if _is_gogo_a1_motor_task(args.task):
            if str(args.task or "").startswith("Gogo-A1-PACE"):
                os.environ.setdefault("GOGO_A1_MAX_COMMAND_DELAY_MS", os.environ.get("A1_PACE_COMMAND_DELAY_MS", "7.0"))
                os.environ.setdefault("GOGO_A1_MAX_SENSOR_DELAY_MS", os.environ.get("A1_PACE_SENSOR_DELAY_MS", "0.0"))
            _gogo_verify_a1_motor_runtime(env, args.task)
            _gogo_install_a1_motor_latency_model(env)
        print("[A1_REENTRY_EVAL] environment ready", flush=True)

        base_env = env.unwrapped
        robot = base_env.scene["robot"]
        action_term = _gogo_get_joint_pos_action_term(env)
        action_joint_names = list(getattr(action_term, "_joint_names", []))
        if action_joint_names != list(A1_PACE_JOINT_ORDER):
            raise RuntimeError(f"unexpected action joint order: {action_joint_names}")
        joint_ids, joint_names = robot.find_joints(A1_PACE_JOINT_ORDER, preserve_order=True)
        foot_body_ids, foot_names = robot.find_bodies(A1_PACE_FOOT_BODY_ORDER, preserve_order=True)
        contact_sensor = base_env.scene.sensors["contact_forces"]
        foot_contact_ids, contact_foot_names = contact_sensor.find_bodies(A1_PACE_FOOT_BODY_ORDER, preserve_order=True)
        rear_foot_indices = torch.tensor(
            [i for i, name in enumerate(foot_names) if str(name).startswith("R")],
            dtype=torch.long,
            device=base_env.device,
        )

        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        print("[A1_REENTRY_EVAL] wrapper ready", flush=True)
        checkpoint = retrieve_file_path(args.checkpoint)
        if agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        elif agent_cfg.class_name == "DistillationRunner":
            runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        else:
            raise ValueError(f"unsupported runner class: {agent_cfg.class_name}")
        runner.load(checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        policy_nn = getattr(runner.alg, "policy", getattr(runner.alg, "actor_critic", None))
        print("[A1_REENTRY_EVAL] policy loaded", flush=True)

        def set_command(command: tuple[float, float, float]) -> None:
            command_term = base_env.command_manager.get_term("base_velocity")
            target = torch.tensor(command, dtype=command_term.vel_command_b.dtype, device=command_term.vel_command_b.device)
            command_term.vel_command_b[:, :3] = target
            command_term.time_left[:] = 1.0e9
            if hasattr(command_term, "is_heading_env"):
                command_term.is_heading_env[:] = False
            if hasattr(command_term, "is_standing_env"):
                command_term.is_standing_env[:] = torch.linalg.norm(target[:3]) <= float(args.command_threshold)

        def command_at_step(step: int) -> tuple[float, float, float]:
            step_dt = float(base_env.step_dt)
            elapsed = step * step_dt
            cursor = 0.0
            ramp_s = max(float(args.command_ramp_s), 0.0)
            for index, (vx, vy, wz, duration) in enumerate(schedule):
                start = cursor
                cursor += duration
                if elapsed < cursor:
                    command = (vx, vy, wz)
                    if index > 0 and ramp_s > 0.0:
                        previous = schedule[index - 1][:3]
                        alpha = min(max((elapsed - start) / min(ramp_s, duration), 0.0), 1.0)
                        return tuple(float(previous[i] + alpha * (command[i] - previous[i])) for i in range(3))
                    return command
            vx, vy, wz, _duration = schedule[-1]
            return (vx, vy, wz)

        def leg_swing_gate(command_tensor) -> tuple[torch.Tensor, torch.Tensor]:
            planar_speed = torch.linalg.norm(command_tensor[:, :2], dim=1)
            yaw_speed = 0.35 * torch.abs(command_tensor[:, 2])
            frequency = torch.clamp(TROT_F_MIN + TROT_F_GAIN * (planar_speed + yaw_speed), min=TROT_F_MIN, max=TROT_F_MAX)
            phase = torch.remainder(base_env.episode_length_buf.to(torch.float32) * base_env.step_dt * frequency, 1.0)
            offsets = torch.tensor(TROT_FOOT_PHASE_OFFSETS, dtype=torch.float32, device=phase.device)
            leg_phase = torch.remainder(phase.unsqueeze(1) + offsets.unsqueeze(0), 1.0)
            swing = torch.sigmoid(TROT_GATE_SHARPNESS * torch.sin(2.0 * math.pi * leg_phase))
            start = min(max(float(args.swing_start_tolerance), 0.0), 0.24)
            end = min(max(float(args.swing_end_tolerance), 0.0), 0.24)
            sharpness = max(float(args.transition_sharpness), 1.0)
            mid_swing = torch.sigmoid(sharpness * (leg_phase - start)) * torch.sigmoid(
                sharpness * (0.5 - end - leg_phase)
            )
            return swing, swing * mid_swing

        first_command = command_at_step(0)
        set_command(first_command)
        obs = env.get_observations()
        if policy_nn is not None and hasattr(policy_nn, "reset"):
            policy_nn.reset(torch.ones(base_env.num_envs, dtype=torch.bool, device=base_env.device))
        with torch.inference_mode():
            for _ in range(max(args.warmup_steps, 0)):
                set_command(first_command)
                obs = env.get_observations()
                actions = policy_nn.act(obs) if args.sample_actions and hasattr(policy_nn, "act") else policy(obs)
                obs, _, dones, _ = env.step(actions)
                if policy_nn is not None and hasattr(policy_nn, "reset"):
                    policy_nn.reset(dones.to(dtype=torch.bool).flatten())
        print("[A1_REENTRY_EVAL] warmup complete", flush=True)

        schedule_steps = int(round(sum(segment[3] for segment in schedule) / float(base_env.step_dt)))
        total_steps = args.steps if args.steps > 0 else schedule_steps
        total_steps = max(total_steps, 1)
        reentry_window_steps = max(int(round(float(args.reentry_window_s) / float(base_env.step_dt))), 1)
        reentry_steps_left = 0
        prev_active = math.sqrt(sum(value * value for value in first_command)) > float(args.command_threshold)

        samples = {
            "actions": [],
            "targets": [],
            "joint_vel": [],
            "base_z": [],
            "roll": [],
            "pitch": [],
            "dones": [],
            "base_contact": [],
            "base_pose_fall": [],
            "command": [],
            "active": [],
            "forward": [],
            "backward": [],
            "standing": [],
            "reentry": [],
            "contact": [],
            "swing_gate": [],
            "tolerant_swing_gate": [],
            "foot_clearance": [],
            "foot_planar_vel": [],
            "rear_foot_x_b": [],
            "vel_error_xy": [],
        }
        reentry_count = 0

        with torch.inference_mode():
            for step in range(total_steps):
                command = command_at_step(step)
                active_now = math.sqrt(sum(value * value for value in command)) > float(args.command_threshold)
                if active_now and not prev_active:
                    reentry_steps_left = reentry_window_steps
                    reentry_count += 1
                prev_active = active_now

                set_command(command)
                obs = env.get_observations()
                actions = policy_nn.act(obs) if args.sample_actions and hasattr(policy_nn, "act") else policy(obs)
                obs, _, dones, _ = env.step(actions)
                if policy_nn is not None and hasattr(policy_nn, "reset"):
                    policy_nn.reset(dones.to(dtype=torch.bool).flatten())
                set_command(command)
                try:
                    base_contact = base_env.termination_manager.get_term("base_contact")
                except (KeyError, ValueError):
                    base_contact = torch.zeros(base_env.num_envs, dtype=torch.bool, device=base_env.device)
                try:
                    base_pose_fall = base_env.termination_manager.get_term("base_pose_fall")
                except (KeyError, ValueError):
                    base_pose_fall = torch.zeros(base_env.num_envs, dtype=torch.bool, device=base_env.device)

                command_env = base_env.command_manager.get_command("base_velocity")[:, :3].detach().clone()
                active_mask = torch.linalg.norm(command_env[:, :3], dim=1) > float(args.command_threshold)
                forward_mask = command_env[:, 0] > 0.10
                backward_mask = command_env[:, 0] < -0.10
                standing_mask = ~active_mask
                swing_gate, tolerant_swing_gate = leg_swing_gate(command_env)
                contact_forces = contact_sensor.data.net_forces_w_history[:, :, foot_contact_ids, :]
                contact = torch.max(torch.linalg.norm(contact_forces, dim=-1), dim=1)[0] > float(args.contact_threshold)
                foot_pos_w = robot.data.body_pos_w[:, foot_body_ids, :]
                foot_vel_w = robot.data.body_lin_vel_w[:, foot_body_ids, :]
                foot_clearance = foot_pos_w[:, :, 2] - base_env.scene.env_origins[:, 2].unsqueeze(1) - 0.012
                foot_planar_vel = torch.linalg.norm(foot_vel_w[:, :, :2], dim=-1)
                rear_vec_w = foot_pos_w[:, rear_foot_indices, :] - robot.data.root_pos_w[:, None, :]
                rear_quat = robot.data.root_quat_w[:, None, :].expand(-1, rear_vec_w.shape[1], -1).reshape(-1, 4)
                rear_vec_b = math_utils.quat_apply_inverse(rear_quat, rear_vec_w.reshape(-1, 3)).reshape(
                    base_env.num_envs, rear_vec_w.shape[1], 3
                )
                roll, pitch, _yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
                reentry_mask = torch.full(
                    (base_env.num_envs,), reentry_steps_left > 0, dtype=torch.bool, device=base_env.device
                )

                samples["actions"].append(actions.detach().clone())
                samples["targets"].append(action_term.processed_actions.detach().clone())
                samples["joint_vel"].append(robot.data.joint_vel[:, joint_ids].detach().clone())
                samples["base_z"].append((robot.data.root_pos_w[:, 2] - base_env.scene.env_origins[:, 2]).detach().clone())
                samples["roll"].append(roll.detach().clone())
                samples["pitch"].append(pitch.detach().clone())
                samples["dones"].append(dones.to(dtype=torch.bool).flatten().detach().clone())
                samples["base_contact"].append(base_contact.to(dtype=torch.bool).flatten().detach().clone())
                samples["base_pose_fall"].append(base_pose_fall.to(dtype=torch.bool).flatten().detach().clone())
                samples["command"].append(command_env)
                samples["active"].append(active_mask.detach().clone())
                samples["forward"].append(forward_mask.detach().clone())
                samples["backward"].append(backward_mask.detach().clone())
                samples["standing"].append(standing_mask.detach().clone())
                samples["reentry"].append(reentry_mask.detach().clone())
                samples["contact"].append(contact.detach().clone())
                samples["swing_gate"].append(swing_gate.detach().clone())
                samples["tolerant_swing_gate"].append(tolerant_swing_gate.detach().clone())
                samples["foot_clearance"].append(foot_clearance.detach().clone())
                samples["foot_planar_vel"].append(foot_planar_vel.detach().clone())
                samples["rear_foot_x_b"].append(rear_vec_b[:, :, 0].detach().clone())
                samples["vel_error_xy"].append(torch.linalg.norm(robot.data.root_lin_vel_b[:, :2] - command_env[:, :2], dim=1).detach().clone())

                if reentry_steps_left > 0:
                    reentry_steps_left -= 1
        print("[A1_REENTRY_EVAL] rollout complete", flush=True)

        try:
            stacked = {name: torch.stack(values).detach().cpu() for name, values in samples.items()}
        except Exception as exc:
            print(f"[A1_REENTRY_EVAL][ERROR] failed to stack samples: {exc!r}", flush=True)
            raise
        active = stacked["active"]
        backward = stacked["backward"]
        forward = stacked["forward"]
        standing = stacked["standing"]
        reentry = stacked["reentry"]
        contact = stacked["contact"]
        swing_strict = stacked["swing_gate"] > float(args.strict_swing_gate)
        swing_tolerant = stacked["tolerant_swing_gate"] > float(args.strict_swing_gate)
        transition_swing = (stacked["swing_gate"] > 0.20) & ~swing_tolerant
        moving_low = (stacked["foot_planar_vel"] > float(args.moving_foot_threshold)) & (
            stacked["foot_clearance"] < float(args.low_clearance_m)
        )
        active_feet = active.unsqueeze(-1).expand_as(contact)
        backward_feet = backward.unsqueeze(-1).expand_as(contact)
        forward_feet = forward.unsqueeze(-1).expand_as(contact)
        reentry_feet = reentry.unsqueeze(-1).expand_as(contact)

        def by_foot_rate(numerator, denominator) -> list[float]:
            values = []
            for foot_i in range(len(foot_names)):
                denom = denominator[..., foot_i].to(torch.float32).sum()
                if float(denom.item()) <= 0.0:
                    values.append(0.0)
                else:
                    values.append(float((numerator[..., foot_i] & denominator[..., foot_i]).to(torch.float32).sum().item() / denom.item()))
            return values

        backward_rear_x = stacked["rear_foot_x_b"][backward]
        result = {
            "task": args.task,
            "checkpoint": str(Path(checkpoint).resolve()),
            "num_envs": args.num_envs,
            "steps": int(total_steps),
            "seconds": round(float(total_steps) * float(base_env.step_dt), 3),
            "warmup_steps": int(max(args.warmup_steps, 0)),
            "command_ramp_s": float(args.command_ramp_s),
            "schedule": [
                {"vx": vx, "vy": vy, "wz": wz, "duration_s": duration} for vx, vy, wz, duration in schedule
            ],
            "reentry_count": int(reentry_count),
            "foot_order": list(foot_names),
            "contact_foot_order": list(contact_foot_names),
            "done_count": int(stacked["dones"].sum().item()),
            "done_rate_per_step_env": float(stacked["dones"].to(torch.float32).mean().item()),
            "env_steps_with_done": int(torch.any(stacked["dones"], dim=1).sum().item()),
            "base_contact_count": int(stacked["base_contact"].sum().item()),
            "base_pose_fall_count": int(stacked["base_pose_fall"].sum().item()),
            "base_z_mean": float(stacked["base_z"].mean().item()),
            "base_z_p05": quantile(stacked["base_z"], 0.05),
            "base_z_min": float(stacked["base_z"].min().item()),
            "roll_abs_p95_rad": quantile(torch.abs(stacked["roll"]), 0.95),
            "pitch_abs_p95_rad": quantile(torch.abs(stacked["pitch"]), 0.95),
            "vel_error_xy_mean": float(stacked["vel_error_xy"][active].mean().item()) if active.any() else 0.0,
            "action_delta_rms": temporal_delta_rms(stacked["actions"]),
            "action_jerk_rms": temporal_jerk_rms(stacked["actions"]),
            "target_delta_rms": temporal_delta_rms(stacked["targets"]),
            "target_jerk_rms": temporal_jerk_rms(stacked["targets"]),
            "command_delta_rms": temporal_delta_rms(stacked["command"]),
            "command_jerk_rms": temporal_jerk_rms(stacked["command"]),
            "joint_vel_rms": float(torch.sqrt(torch.mean(torch.square(stacked["joint_vel"]))).item()),
            "swing_contact_rate_strict": rate(contact, active_feet & swing_strict),
            "swing_contact_rate_tolerant": rate(contact, active_feet & swing_tolerant),
            "transition_contact_rate": rate(contact, active_feet & transition_swing),
            "swing_contact_rate_strict_by_foot": by_foot_rate(contact, active_feet & swing_strict),
            "swing_contact_rate_tolerant_by_foot": by_foot_rate(contact, active_feet & swing_tolerant),
            "moving_low_clearance_rate_active": rate(moving_low, active_feet),
            "moving_low_clearance_rate_active_by_foot": by_foot_rate(moving_low, active_feet),
            "forward_swing_contact_rate_tolerant": rate(contact, forward_feet & swing_tolerant),
            "backward_swing_contact_rate_tolerant": rate(contact, backward_feet & swing_tolerant),
            "reentry_swing_contact_rate_tolerant": rate(contact, reentry_feet & swing_tolerant),
            "reentry_base_z_min": float(masked_values(stacked["base_z"], reentry).min().item()) if reentry.any() else 0.0,
            "reentry_pitch_abs_p95_rad": quantile(torch.abs(masked_values(stacked["pitch"], reentry)), 0.95) if reentry.any() else 0.0,
            "backward_base_z_p05": quantile(masked_values(stacked["base_z"], backward), 0.05) if backward.any() else 0.0,
            "backward_base_z_min": float(masked_values(stacked["base_z"], backward).min().item()) if backward.any() else 0.0,
            "backward_pitch_abs_p95_rad": quantile(torch.abs(masked_values(stacked["pitch"], backward)), 0.95) if backward.any() else 0.0,
            "backward_rear_foot_x_b_mean": float(backward_rear_x.mean().item()) if backward_rear_x.numel() else 0.0,
            "backward_rear_foot_x_b_p95": quantile(backward_rear_x, 0.95) if backward_rear_x.numel() else 0.0,
            "standing_action_delta_rms": temporal_delta_rms(stacked["actions"], standing),
            "standing_foot_planar_vel_mean": masked_mean(stacked["foot_planar_vel"], standing.unsqueeze(-1).expand_as(stacked["foot_planar_vel"])),
        }
        text = json.dumps(result, indent=2, ensure_ascii=False)
        print(text, flush=True)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        return 0
    finally:
        if env is not None:
            env.close()
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
