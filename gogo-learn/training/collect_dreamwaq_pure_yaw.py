#!/usr/bin/env python3
"""Collect controller-neutral pure-yaw telemetry from a DreamWaQ checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", Path(__file__).resolve().parents[2] / "IsaacLab"))
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"
for path in (REPO_ROOT, RSL_RL_SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher

import cli_args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="Gogo-A1-PACE-DreamWaQ-FlatStart-OnlineRMS-v0")
    parser.add_argument("--yaw", type=float, required=True, choices=(-0.4, 0.4))
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--warmup", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    return parser


args = build_parser().parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_ext.a1_locomotion  # noqa: E402,F401
from analysis.pure_yaw_counterfactual import CANONICAL_FEET, SCHEMA  # noqa: E402


CANONICAL_JOINTS = tuple(
    f"{leg}_{joint}_joint"
    for leg in CANONICAL_FEET
    for joint in ("hip", "thigh", "calf")
)


def _configure_environment(env_cfg) -> None:
    env_cfg.scene.num_envs = 1
    env_cfg.episode_length_s = 1_000_000.0
    env_cfg.seed = 42
    command = env_cfg.commands.base_velocity
    command.heading_command = False
    command.rel_heading_envs = 0.0
    command.rel_standing_envs = 0.0
    command.resampling_time_range = (1.0e9, 1.0e9)
    command.ranges.lin_vel_x = (0.0, 0.0)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (args.yaw, args.yaw)
    events = getattr(env_cfg, "events", None)
    if events is not None:
        for name in ("actuator_gains", "base_com"):
            if hasattr(events, name):
                setattr(events, name, None)
        if getattr(events, "add_base_mass", None) is not None:
            events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
        if getattr(events, "physics_material", None) is not None:
            events.physics_material.params["static_friction_range"] = (1.0, 1.0)
            events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
            events.physics_material.params["restitution_range"] = (0.0, 0.0)


def _force_command(base_env) -> torch.Tensor:
    command = base_env.command_manager.get_command("base_velocity")
    command[:, :3] = torch.tensor([0.0, 0.0, args.yaw], dtype=command.dtype, device=command.device)
    term = base_env.command_manager.get_term("base_velocity")
    term.time_left[:] = 1.0e9
    if hasattr(term, "is_heading_env"):
        term.is_heading_env[:] = False
    if hasattr(term, "is_standing_env"):
        term.is_standing_env[:] = False
    return command


def _as_list(tensor) -> list:
    return tensor.detach().cpu().tolist()


def main() -> None:
    if not args.checkpoint:
        raise ValueError("--checkpoint is required")
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    _configure_environment(env_cfg)
    agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, args)
    env = gym.make(args.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    try:
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        policy_nn = runner.alg.policy
        base_env = env.unwrapped
        robot = base_env.scene["robot"]
        contact_sensor = base_env.scene.sensors["contact_forces"]
        foot_ids, foot_names = robot.find_bodies([f"{leg}_foot" for leg in CANONICAL_FEET], preserve_order=True)
        sensor_foot_ids, _ = contact_sensor.find_bodies([f"{leg}_foot" for leg in CANONICAL_FEET], preserve_order=True)
        joint_ids, joint_names = robot.find_joints(list(CANONICAL_JOINTS), preserve_order=True)
        if foot_names != [f"{leg}_foot" for leg in CANONICAL_FEET] or joint_names != list(CANONICAL_JOINTS):
            raise RuntimeError(f"A1 name mapping mismatch: feet={foot_names}, joints={joint_names}")

        env.reset()
        dt = float(base_env.step_dt)
        warmup_steps = round(args.warmup / dt)
        total_steps = warmup_steps + round(args.duration / dt)
        samples = []
        with torch.inference_mode():
            for step in range(total_steps):
                command = _force_command(base_env)
                obs = env.get_observations()
                actions = policy(obs)
                _, _, dones, _ = env.step(actions)
                _force_command(base_env)
                if hasattr(policy_nn, "reset"):
                    policy_nn.reset(dones)
                if bool(dones[0]):
                    raise RuntimeError(f"DreamWaQ terminated at step {step}")
                if step < warmup_steps:
                    continue

                roll, pitch, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
                contact_force = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_foot_ids, :], dim=-1)
                sample = {
                    "t": (step - warmup_steps) * dt,
                    "command_b": _as_list(command[0, :3]),
                    "base_lin_vel_b": _as_list(robot.data.root_lin_vel_b[0]),
                    "base_ang_vel_b": _as_list(robot.data.root_ang_vel_b[0]),
                    "base_rpy": [float(roll[0]), float(pitch[0]), float(yaw[0])],
                    "base_height": float(robot.data.root_pos_w[0, 2] - base_env.scene.env_origins[0, 2]),
                    "foot_pos_w": _as_list(robot.data.body_pos_w[0, foot_ids, :]),
                    "foot_vel_w": _as_list(robot.data.body_lin_vel_w[0, foot_ids, :]),
                    "foot_contact": _as_list(contact_force[0] > 0.5),
                    "joint_pos": _as_list(robot.data.joint_pos[0, joint_ids]),
                    "joint_vel": _as_list(robot.data.joint_vel[0, joint_ids]),
                    "joint_torque": _as_list(robot.data.applied_torque[0, joint_ids]),
                    "policy_action": _as_list(actions[0]),
                }
                samples.append(sample)

        metadata = {
            "schema": SCHEMA,
            "controller": "dreamwaq",
            "source": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "task": args.task,
            "feet_order": list(CANONICAL_FEET),
            "joint_order": list(CANONICAL_JOINTS),
            "frame": {"world": "x-forward,y-left,z-up", "body": "x-forward,y-left,z-up"},
            "commanded_yaw": args.yaw,
            "step_dt": dt,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps({"metadata": metadata}) + "\n")
            for sample in samples:
                stream.write(json.dumps(sample) + "\n")
        print(f"wrote {len(samples)} samples to {args.output}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
