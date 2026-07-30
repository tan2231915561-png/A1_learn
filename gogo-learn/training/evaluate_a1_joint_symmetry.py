#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

import cli_args  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate A1 hip symmetry and outward bias in IsaacLab play.")
    parser.add_argument("--task", default="Gogo-A1-PACE-Paper-Flat-Speed-Impact-Play-v0")
    parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--warmup_steps", type=int, default=150)
    parser.add_argument("--measure_steps", type=int, default=250)
    parser.add_argument(
        "--commands",
        default="0,0,0;0.30,0,0",
        help="Semicolon-separated vx,vy,wz commands.",
    )
    parser.add_argument("--out", type=Path)
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli, hydra_args = build_parser().parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent  # noqa: E402
from isaaclab.utils.math import euler_xyz_from_quat  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import isaaclab_ext.a1_locomotion  # noqa: F401,E402
from training.isaaclab_train import (  # noqa: E402
    _gogo_get_joint_pos_action_term,
    _gogo_install_a1_motor_latency_model,
    _gogo_verify_a1_motor_runtime,
    _is_gogo_a1_motor_task,
)


PACE_ORDER = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
)


def parse_commands(value: str) -> list[tuple[float, float, float]]:
    commands = []
    for item in value.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [float(part.strip()) for part in item.split(",")]
        if len(parts) != 3:
            raise ValueError(f"command must be vx,vy,wz, got {item!r}")
        commands.append((parts[0], parts[1], parts[2]))
    if not commands:
        raise ValueError("at least one command is required")
    return commands


def stats(values: torch.Tensor) -> dict[str, float]:
    values = values.detach().flatten().to(torch.float32)
    if values.numel() == 0:
        return {"mean": 0.0, "p95_abs": 0.0, "max_abs": 0.0}
    return {
        "mean": float(values.mean().item()),
        "p95_abs": float(torch.quantile(values.abs(), 0.95).item()),
        "max_abs": float(values.abs().max().item()),
    }


def set_command(base_env, command: tuple[float, float, float]) -> None:
    command_term = base_env.command_manager.get_term("base_velocity")
    command_tensor = command_term.vel_command_b
    fixed = torch.tensor(command, dtype=command_tensor.dtype, device=command_tensor.device)
    command_tensor[:, :3] = fixed
    command_term.time_left[:] = 1.0e9
    command_term.is_heading_env[:] = False
    command_term.is_standing_env[:] = False


def summarize_phase(samples: list[dict[str, torch.Tensor]], command: tuple[float, float, float], joint_names: list[str]) -> dict:
    pos = torch.cat([sample["pos"] for sample in samples], dim=0)
    target = torch.cat([sample["target"] for sample in samples], dim=0)
    action = torch.cat([sample["action"] for sample in samples], dim=0)
    base_z = torch.cat([sample["base_z"] for sample in samples], dim=0)
    roll = torch.cat([sample["roll"] for sample in samples], dim=0)
    pitch = torch.cat([sample["pitch"] for sample in samples], dim=0)
    dones = torch.cat([sample["dones"] for sample in samples], dim=0)

    idx = {name: i for i, name in enumerate(joint_names)}
    hip_names = ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"]
    hip = {name: pos[:, idx[name]] for name in hip_names}
    hip_target = {name: target[:, idx[name]] for name in hip_names}
    hip_action = {name: action[:, idx[name]] for name in hip_names}

    outward_pos = torch.stack(
        [hip["FL_hip_joint"], -hip["FR_hip_joint"], hip["RL_hip_joint"], -hip["RR_hip_joint"]],
        dim=1,
    )
    outward_target = torch.stack(
        [
            hip_target["FL_hip_joint"],
            -hip_target["FR_hip_joint"],
            hip_target["RL_hip_joint"],
            -hip_target["RR_hip_joint"],
        ],
        dim=1,
    )
    mirror_sum_pos = torch.stack(
        [hip["FL_hip_joint"] + hip["FR_hip_joint"], hip["RL_hip_joint"] + hip["RR_hip_joint"]],
        dim=1,
    )
    mirror_sum_target = torch.stack(
        [
            hip_target["FL_hip_joint"] + hip_target["FR_hip_joint"],
            hip_target["RL_hip_joint"] + hip_target["RR_hip_joint"],
        ],
        dim=1,
    )
    side_mag_diff_pos = torch.stack(
        [
            hip["FL_hip_joint"].abs() - hip["FR_hip_joint"].abs(),
            hip["RL_hip_joint"].abs() - hip["RR_hip_joint"].abs(),
        ],
        dim=1,
    )
    action_mirror_sum = torch.stack(
        [
            hip_action["FL_hip_joint"] + hip_action["FR_hip_joint"],
            hip_action["RL_hip_joint"] + hip_action["RR_hip_joint"],
        ],
        dim=1,
    )

    return {
        "command": {"vx": command[0], "vy": command[1], "wz": command[2]},
        "samples": int(pos.shape[0]),
        "done_count": int(dones.sum().item()),
        "done_rate": float(dones.to(torch.float32).mean().item()),
        "base_z_mean": float(base_z.mean().item()),
        "roll_abs_p95_rad": float(torch.quantile(roll.abs(), 0.95).item()),
        "pitch_abs_p95_rad": float(torch.quantile(pitch.abs(), 0.95).item()),
        "hip_outward_pos_rad": stats(outward_pos),
        "hip_outward_target_rad": stats(outward_target),
        "hip_mirror_sum_pos_rad": stats(mirror_sum_pos),
        "hip_mirror_sum_target_rad": stats(mirror_sum_target),
        "hip_side_magnitude_diff_pos_rad": stats(side_mag_diff_pos),
        "hip_action_mirror_sum": stats(action_mirror_sum),
        "hip_pos_mean_by_joint_rad": {name: float(hip[name].mean().item()) for name in hip_names},
        "hip_target_mean_by_joint_rad": {name: float(hip_target[name].mean().item()) for name in hip_names},
        "hip_action_mean_by_joint": {name: float(hip_action[name].mean().item()) for name in hip_names},
    }


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg) -> None:
    if not args_cli.checkpoint:
        raise ValueError("--checkpoint is required")
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.log_dir = str(Path(args_cli.checkpoint).resolve().parent)

    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "base_velocity"):
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    if _is_gogo_a1_motor_task(args_cli.task):
        if args_cli.task.startswith("Gogo-A1-PACE"):
            os.environ.setdefault("GOGO_A1_MAX_COMMAND_DELAY_MS", os.environ.get("A1_PACE_COMMAND_DELAY_MS", "7.0"))
            os.environ.setdefault("GOGO_A1_MAX_SENSOR_DELAY_MS", os.environ.get("A1_PACE_SENSOR_DELAY_MS", "0.0"))
        _gogo_verify_a1_motor_runtime(env, args_cli.task)
        _gogo_install_a1_motor_latency_model(env)

    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    action_term = _gogo_get_joint_pos_action_term(env)
    joint_names = list(getattr(action_term, "_joint_names", []))
    if joint_names != list(PACE_ORDER):
        raise RuntimeError(f"unexpected action joint order: {joint_names}")
    joint_ids = torch.tensor([robot.joint_names.index(name) for name in joint_names], device=robot.device)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    checkpoint = retrieve_file_path(args_cli.checkpoint)
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"unsupported runner class: {agent_cfg.class_name}")
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    policy_nn = getattr(runner.alg, "policy", getattr(runner.alg, "actor_critic", None))

    phase_results = []
    obs = env.get_observations()
    commands = parse_commands(args_cli.commands)
    for command in commands:
        set_command(base_env, command)
        obs = env.get_observations()
        if hasattr(policy_nn, "reset"):
            policy_nn.reset(torch.ones(base_env.num_envs, dtype=torch.bool, device=base_env.device))
        for _ in range(args_cli.warmup_steps):
            set_command(base_env, command)
            obs = env.get_observations()
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                if hasattr(policy_nn, "reset"):
                    policy_nn.reset(dones)

        samples: list[dict[str, torch.Tensor]] = []
        for _ in range(args_cli.measure_steps):
            set_command(base_env, command)
            obs = env.get_observations()
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                if hasattr(policy_nn, "reset"):
                    policy_nn.reset(dones)
            set_command(base_env, command)
            roll, pitch, _yaw = euler_xyz_from_quat(robot.data.root_quat_w)
            samples.append(
                {
                    "pos": robot.data.joint_pos[:, joint_ids].detach().cpu(),
                    "target": action_term.processed_actions.detach().cpu(),
                    "action": actions.detach().cpu(),
                    "dones": dones.detach().cpu(),
                    "base_z": robot.data.root_pos_w[:, 2].detach().cpu(),
                    "roll": roll.detach().cpu(),
                    "pitch": pitch.detach().cpu(),
                }
            )
        phase_results.append(summarize_phase(samples, command, joint_names))

    result = {
        "checkpoint": str(Path(checkpoint).resolve()),
        "task": args_cli.task,
        "num_envs": args_cli.num_envs,
        "warmup_steps": args_cli.warmup_steps,
        "measure_steps": args_cli.measure_steps,
        "joint_order": joint_names,
        "phases": phase_results,
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args_cli.out:
        args_cli.out.parent.mkdir(parents=True, exist_ok=True)
        args_cli.out.write_text(text + "\n", encoding="utf-8")
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
