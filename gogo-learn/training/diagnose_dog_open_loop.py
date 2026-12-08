#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the servo dog with open-loop joint position targets for visual/physics diagnostics."
    )
    parser.add_argument("--task", default="Gogo-Dog-Servo-Flat-Fast-Elegant-Play-v1")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=0, help="0 means run until the GUI window is closed.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--mode", choices=("stand", "trot", "bound", "pace", "crawl"), default="trot")
    parser.add_argument("--frequency", type=float, default=1.8, help="Open-loop gait frequency in Hz.")
    parser.add_argument("--hip_abduction_amp", type=float, default=0.035, help="Target delta in radians.")
    parser.add_argument("--hip_pitch_amp", type=float, default=0.16, help="Target delta in radians.")
    parser.add_argument("--knee_amp", type=float, default=0.22, help="Target delta in radians.")
    parser.add_argument("--hip_pitch_bias", type=float, default=0.0, help="Extra target delta in radians.")
    parser.add_argument("--knee_bias", type=float, default=0.0, help="Extra target delta in radians.")
    parser.add_argument("--knee_phase", type=float, default=1.35, help="Knee phase lead relative to hip pitch in radians.")
    parser.add_argument("--reverse", action="store_true", help="Flip hip/knee target signs to test joint direction.")
    parser.add_argument("--command_x", type=float, default=0.25, help="Only used for command visualization/logging.")
    parser.add_argument("--command_y", type=float, default=0.0)
    parser.add_argument("--command_yaw", type=float, default=0.0)
    parser.add_argument("--print_interval", type=float, default=1.0, help="Seconds between diagnostic prints.")
    parser.add_argument(
        "--enable_randomization",
        action="store_true",
        help="Keep startup randomization enabled. Default disables it for repeatable physical diagnosis.",
    )
    parser.add_argument("--clip_raw_action", type=float, default=3.0, help="Clamp raw env actions before env.step().")
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg

import isaaclab_ext.a1_locomotion  # noqa: F401


LEG_PHASES = {
    "trot": {"fl": 0.0, "rr": 0.0, "fr": math.pi, "rl": math.pi},
    "bound": {"fl": 0.0, "fr": 0.0, "rl": math.pi, "rr": math.pi},
    "pace": {"fl": 0.0, "rl": 0.0, "fr": math.pi, "rr": math.pi},
    "crawl": {"fl": 0.0, "rr": 0.5 * math.pi, "fr": math.pi, "rl": 1.5 * math.pi},
}


def _as_action_scale(action_term, device: torch.device) -> torch.Tensor:
    scale = action_term._scale
    if torch.is_tensor(scale):
        return scale[0].to(device=device, dtype=torch.float32)
    return torch.full((action_term.action_dim,), float(scale), device=device)


def _leg_name(joint_name: str) -> str:
    return joint_name.split("_", maxsplit=1)[0].lower()


def _target_delta_for_joint(joint_name: str, phase: torch.Tensor) -> torch.Tensor:
    if args_cli.mode == "stand":
        return torch.zeros_like(phase)

    leg_phase = LEG_PHASES[args_cli.mode][_leg_name(joint_name)]
    angle = phase + leg_phase
    direction = -1.0 if args_cli.reverse else 1.0

    if "hip_abduction" in joint_name:
        side_sign = -1.0 if _leg_name(joint_name) in {"fr", "rr"} else 1.0
        return side_sign * args_cli.hip_abduction_amp * torch.sin(angle)
    if "hip_pitch" in joint_name:
        return args_cli.hip_pitch_bias + direction * args_cli.hip_pitch_amp * torch.sin(angle)
    if "knee" in joint_name:
        return args_cli.knee_bias + direction * args_cli.knee_amp * torch.sin(angle + args_cli.knee_phase)
    return torch.zeros_like(phase)


def _make_raw_actions(
    step: int,
    env,
    joint_names: list[str],
    action_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    base_env = env.unwrapped
    t = step * base_env.step_dt
    phase = torch.full(
        (base_env.num_envs,),
        2.0 * math.pi * args_cli.frequency * t,
        dtype=torch.float32,
        device=base_env.device,
    )
    target_delta = torch.stack([_target_delta_for_joint(name, phase) for name in joint_names], dim=1)
    raw_actions = target_delta / torch.clamp(action_scale.unsqueeze(0), min=1.0e-6)
    if args_cli.clip_raw_action > 0.0:
        raw_actions = torch.clamp(raw_actions, -args_cli.clip_raw_action, args_cli.clip_raw_action)
        target_delta = raw_actions * action_scale.unsqueeze(0)
    return raw_actions, target_delta


def _disable_randomization(env_cfg) -> None:
    events = getattr(env_cfg, "events", None)
    if events is None or args_cli.enable_randomization:
        return

    for name in ("base_external_force_torque", "push_robot", "actuator_gains", "joint_parameters"):
        if hasattr(events, name):
            setattr(events, name, None)

    if getattr(events, "add_base_mass", None) is not None:
        events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
    if getattr(events, "physics_material", None) is not None:
        events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        events.physics_material.params["restitution_range"] = (0.0, 0.0)


def _configure_commands(env_cfg) -> None:
    commands = getattr(env_cfg, "commands", None)
    if commands is None or not hasattr(commands, "base_velocity"):
        return
    command_cfg = commands.base_velocity
    command_cfg.heading_command = False
    command_cfg.rel_heading_envs = 0.0
    command_cfg.rel_standing_envs = 0.0
    command_cfg.resampling_time_range = (1.0e9, 1.0e9)
    command_cfg.ranges.lin_vel_x = (args_cli.command_x, args_cli.command_x)
    command_cfg.ranges.lin_vel_y = (args_cli.command_y, args_cli.command_y)
    command_cfg.ranges.ang_vel_z = (args_cli.command_yaw, args_cli.command_yaw)


def _configure_viewer(env_cfg) -> None:
    viewer = getattr(env_cfg, "viewer", None)
    if viewer is None:
        return
    viewer.eye = (0.55, -0.85, 0.42)
    viewer.lookat = (0.0, 0.0, 0.08)
    viewer.origin_type = "asset_root"
    viewer.env_index = 0
    viewer.asset_name = "robot"


def _set_fixed_command(base_env) -> None:
    try:
        command_term = base_env.command_manager.get_term("base_velocity")
    except Exception:
        return
    fixed = torch.tensor(
        [args_cli.command_x, args_cli.command_y, args_cli.command_yaw],
        dtype=torch.float32,
        device=base_env.device,
    ).repeat(base_env.num_envs, 1)
    if hasattr(command_term, "vel_command_b"):
        command_term.vel_command_b[:] = fixed
    if hasattr(command_term, "time_left"):
        command_term.time_left[:] = 1.0e9
    if hasattr(command_term, "is_heading_env"):
        command_term.is_heading_env[:] = False
    if hasattr(command_term, "is_standing_env"):
        command_term.is_standing_env[:] = False


def _find_foot_ids(robot) -> list[int]:
    for names in (
        ["fl_foot", "fr_foot", "rl_foot", "rr_foot"],
        ["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
    ):
        try:
            foot_ids, _ = robot.find_bodies(names, preserve_order=True)
            return list(foot_ids)
        except Exception:
            continue
    return []


def main() -> int:
    env = None
    try:
        env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
        env_cfg.seed = args_cli.seed
        _disable_randomization(env_cfg)
        _configure_commands(env_cfg)
        _configure_viewer(env_cfg)

        env = gym.make(args_cli.task, cfg=env_cfg)
        env.reset()
        base_env = env.unwrapped
        robot = base_env.scene["robot"]
        action_term = base_env.action_manager.get_term("joint_pos")
        joint_names = list(action_term._joint_names)
        action_scale = _as_action_scale(action_term, base_env.device)
        foot_ids = _find_foot_ids(robot)
        start_pos = robot.data.root_pos_w[:, :3].clone()
        last_print_step = -1
        print_steps = max(1, int(args_cli.print_interval / base_env.step_dt))

        print("[OPEN_LOOP] Servo dog open-loop diagnostic started.", flush=True)
        print(
            "[OPEN_LOOP] "
            f"mode={args_cli.mode} freq={args_cli.frequency:.3f}Hz "
            f"hip_abd_amp={args_cli.hip_abduction_amp:.3f} hip_pitch_amp={args_cli.hip_pitch_amp:.3f} "
            f"knee_amp={args_cli.knee_amp:.3f} reverse={args_cli.reverse}",
            flush=True,
        )
        print(f"[OPEN_LOOP] joints={joint_names}", flush=True)
        print(f"[OPEN_LOOP] action_scale={[round(float(v), 4) for v in action_scale.detach().cpu().tolist()]}", flush=True)

        step = 0
        while simulation_app.is_running() and (args_cli.steps <= 0 or step < args_cli.steps):
            _set_fixed_command(base_env)
            actions, target_delta = _make_raw_actions(step, env, joint_names, action_scale)
            env.step(actions)
            _set_fixed_command(base_env)

            if step - last_print_step >= print_steps:
                last_print_step = step
                elapsed = step * base_env.step_dt
                root_pos = robot.data.root_pos_w[:, :3]
                displacement = root_pos - start_pos
                vx = robot.data.root_lin_vel_b[:, 0].mean()
                vy = robot.data.root_lin_vel_b[:, 1].mean()
                wz = robot.data.root_ang_vel_b[:, 2].mean()
                joint_delta = robot.data.joint_pos - robot.data.default_joint_pos
                target_error = robot.data.joint_pos_target - robot.data.joint_pos
                foot_msg = ""
                if foot_ids:
                    foot_z = (robot.data.body_pos_w[:, foot_ids, 2] - base_env.scene.env_origins[:, 2].unsqueeze(1)).mean()
                    foot_xy_speed = torch.linalg.norm(robot.data.body_lin_vel_w[:, foot_ids, :2], dim=-1).mean()
                    foot_msg = f" foot_z={foot_z.item():+.3f} foot_xy_speed={foot_xy_speed.item():.3f}"
                print(
                    "[OPEN_LOOP] "
                    f"t={elapsed:6.2f}s vx={vx.item():+.3f} vy={vy.item():+.3f} wz={wz.item():+.3f} "
                    f"dx={displacement[:, 0].mean().item():+.3f} dy={displacement[:, 1].mean().item():+.3f} "
                    f"raw_abs={actions.abs().mean().item():.3f} target_delta_abs={target_delta.abs().mean().item():.3f} "
                    f"joint_delta_abs={joint_delta.abs().mean().item():.3f} target_err_abs={target_error.abs().mean().item():.3f}"
                    f"{foot_msg}",
                    flush=True,
                )
            step += 1
    finally:
        if env is not None:
            env.close()
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
