#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path("/home/cb/IsaacLab")
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"
DOG_EXPERIMENT = "gogo_dog_servo_flat_fast_elegant_v1"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

from isaaclab.app import AppLauncher

import cli_args


def _latest_checkpoint() -> Path:
    log_root = REPO_ROOT / "logs" / "rsl_rl" / DOG_EXPERIMENT
    checkpoints = sorted(log_root.glob("**/model_*.pt"), key=lambda path: path.stat().st_mtime)
    if not checkpoints:
        raise FileNotFoundError(f"no model_*.pt checkpoints found under {log_root}")
    return checkpoints[-1]


def _resolve_checkpoint(value: str | None) -> Path:
    if value in (None, "", "latest"):
        return _latest_checkpoint()
    checkpoint = Path(value).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = (Path.cwd() / checkpoint).resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    return checkpoint


def _default_output_path(checkpoint: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return REPO_ROOT / "teleop_logs" / f"dog_teleop_{checkpoint.stem}_{timestamp}.csv"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="GUI teleop dog policy and record all 12 joint velocities and torques to CSV."
    )
    parser.add_argument("--task", default="Gogo-Dog-Servo-Flat-Fast-Elegant-v1")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=0, help="0 runs until the GUI is closed.")
    parser.add_argument("--real_time", action="store_true", help="Sleep to roughly match env step time.")
    parser.add_argument("--record_every", type=int, default=1, help="Write one CSV row every N env steps.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--vx_sensitivity", type=float, default=0.35)
    parser.add_argument("--vy_sensitivity", type=float, default=0.20)
    parser.add_argument("--yaw_sensitivity", type=float, default=0.45)
    parser.add_argument("--fixed_command_x", type=float, default=None, help="Headless/fixed command override.")
    parser.add_argument("--fixed_command_y", type=float, default=None, help="Headless/fixed command override.")
    parser.add_argument("--fixed_command_yaw", type=float, default=None, help="Headless/fixed command override.")
    parser.add_argument("--nominal_dynamics", action="store_true")
    parser.add_argument("--sample_actions", action="store_true")
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    checkpoint = _resolve_checkpoint(args.checkpoint)
    args.checkpoint = str(checkpoint)
    output_path = args.output if args.output is not None else _default_output_path(checkpoint)
    if not output_path.is_absolute():
        output_path = (Path.cwd() / output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    env = None

    try:
        import gymnasium as gym
        import torch
        from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.utils import parse_env_cfg
        from rsl_rl.runners import OnPolicyRunner

        import isaaclab_ext.a1_locomotion  # noqa: F401
        from isaaclab_ext.a1_locomotion.env_cfg import DOG_JOINT_ORDER

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.viewer.eye = (2.2, -2.2, 1.2)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.18)
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.asset_name = "robot"
        env_cfg.sim.device = args.device if args.device is not None else env_cfg.sim.device
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
        env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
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

        agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, args)
        env = gym.make(args.task, cfg=env_cfg)
        base_env = env.unwrapped
        command_term = base_env.command_manager.get_term("base_velocity")
        robot = base_env.scene["robot"]
        joint_ids, joint_names = robot.find_joints(DOG_JOINT_ORDER, preserve_order=True)
        if list(joint_names) != DOG_JOINT_ORDER:
            raise RuntimeError(f"unexpected dog joint order: {joint_names}")

        fixed_command = None
        if args.fixed_command_x is not None or args.fixed_command_y is not None or args.fixed_command_yaw is not None:
            fixed_command = torch.tensor(
                [
                    0.0 if args.fixed_command_x is None else args.fixed_command_x,
                    0.0 if args.fixed_command_y is None else args.fixed_command_y,
                    0.0 if args.fixed_command_yaw is None else args.fixed_command_yaw,
                ],
                dtype=torch.float32,
                device=base_env.device,
            )
        teleop = None
        if fixed_command is None:
            teleop = Se2Keyboard(
                Se2KeyboardCfg(
                    v_x_sensitivity=args.vx_sensitivity,
                    v_y_sensitivity=args.vy_sensitivity,
                    omega_z_sensitivity=args.yaw_sensitivity,
                    sim_device=base_env.device,
                )
            )
            teleop.add_callback("ESCAPE", simulation_app.close)

        def apply_command() -> torch.Tensor:
            if fixed_command is not None:
                command = fixed_command.unsqueeze(0).repeat(base_env.num_envs, 1)
            else:
                command = teleop.advance().unsqueeze(0).repeat(base_env.num_envs, 1)
            command_term.vel_command_b[:] = command
            command_term.time_left[:] = 1.0e9
            command_term.is_heading_env[:] = False
            command_term.is_standing_env[:] = False
            return command

        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=base_env.device)
        policy_nn = runner.alg.policy

        apply_command()
        obs = env.get_observations()
        header = (
            ["step", "time_s", "cmd_x", "cmd_y", "cmd_yaw", "base_vx_b", "base_vy_b", "base_wz_b"]
            + [f"{name}_vel" for name in joint_names]
            + [f"{name}_applied_torque_nm" for name in joint_names]
            + [f"{name}_computed_torque_nm" for name in joint_names]
            + [f"{name}_pos" for name in joint_names]
            + [f"{name}_action" for name in joint_names]
        )

        print(f"[DOG_TELEOP] checkpoint={checkpoint}", flush=True)
        print(f"[DOG_TELEOP] output={output_path}", flush=True)
        if teleop is not None:
            print(str(teleop), flush=True)
            print("[DOG_TELEOP] Click the Isaac Sim viewport. Arrow keys move, Z/X rotate, L zeroes command, ESC exits.", flush=True)
        else:
            print(f"[DOG_TELEOP] fixed_command={fixed_command.detach().cpu().tolist()}", flush=True)
        print(f"[DOG_TELEOP] joint_order={list(joint_names)}", flush=True)

        start_time = time.time()
        step = 0
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.writer(output_file)
            writer.writerow(header)
            while simulation_app.is_running():
                step_start = time.time()
                with torch.inference_mode():
                    command = apply_command()
                    actions = policy_nn.act(obs) if args.sample_actions else policy(obs)
                    obs, _, dones, _ = env.step(actions.to(env.device))
                    apply_command()
                    policy_nn.reset(dones.to(dtype=torch.bool).flatten())

                if step % max(1, args.record_every) == 0:
                    joint_vel = robot.data.joint_vel[0, joint_ids].detach().cpu().tolist()
                    applied_torque = robot.data.applied_torque[0, joint_ids].detach().cpu().tolist()
                    computed_torque = robot.data.computed_torque[0, joint_ids].detach().cpu().tolist()
                    joint_pos = robot.data.joint_pos[0, joint_ids].detach().cpu().tolist()
                    action_values = actions[0].detach().cpu().tolist()
                    base_vx = float(robot.data.root_lin_vel_b[0, 0].detach().cpu().item())
                    base_vy = float(robot.data.root_lin_vel_b[0, 1].detach().cpu().item())
                    base_wz = float(robot.data.root_ang_vel_b[0, 2].detach().cpu().item())
                    command_values = command[0].detach().cpu().tolist()
                    writer.writerow(
                        [
                            step,
                            round(time.time() - start_time, 6),
                            *[round(float(value), 8) for value in command_values],
                            round(base_vx, 8),
                            round(base_vy, 8),
                            round(base_wz, 8),
                            *[round(float(value), 8) for value in joint_vel],
                            *[round(float(value), 8) for value in applied_torque],
                            *[round(float(value), 8) for value in computed_torque],
                            *[round(float(value), 8) for value in joint_pos],
                            *[round(float(value), 8) for value in action_values],
                        ]
                    )
                    if step % (max(1, args.record_every) * 120) == 0:
                        output_file.flush()
                        print(
                            "[DOG_TELEOP] "
                            f"step={step} cmd=({command_values[0]:+.2f},{command_values[1]:+.2f},{command_values[2]:+.2f}) "
                            f"base=({base_vx:+.2f},{base_vy:+.2f},{base_wz:+.2f})",
                            flush=True,
                        )

                step += 1
                if args.max_steps > 0 and step >= args.max_steps:
                    break
                sleep_time = base_env.step_dt - (time.time() - step_start)
                if args.real_time and sleep_time > 0.0:
                    time.sleep(sleep_time)
        return 0
    finally:
        if env is not None:
            env.close()
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
