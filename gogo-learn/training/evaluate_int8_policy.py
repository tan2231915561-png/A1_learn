#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

REPO_ROOT = Path(__file__).resolve().parents[1]
RSL_RL_SCRIPT_DIR = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab")) / "scripts/reinforcement_learning/rsl_rl"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate FP32 vs ESP32-style INT8 A1 policy on fixed velocity commands.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="Gogo-A1-Flat-Student-Play-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--warmup_steps", type=int, default=100)
parser.add_argument("--measure_steps", type=int, default=300)
parser.add_argument("--policy_kind", choices=("fp32", "int8"), default="int8")
parser.add_argument("--clip_actions", action="store_true", help="Clamp actions to [-1, 1] before env.step().")
parser.add_argument("--command", choices=("stand", "forward", "lateral_left", "lateral_right", "yaw"), default="stand")
parser.add_argument("--vx", type=float, default=None)
parser.add_argument("--vy", type=float, default=None)
parser.add_argument("--wz", type=float, default=None)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import isaaclab_ext.a1_locomotion  # noqa: F401


class Esp32StyleInt8Policy:
    def __init__(self, policy_nn):
        self.policy_nn = policy_nn
        self.obs_groups = policy_nn.obs_groups["policy"]
        self.normalizer = policy_nn.actor_obs_normalizer
        self.device = next(policy_nn.actor.parameters()).device
        self.layers = []

        for module in policy_nn.actor:
            if isinstance(module, torch.nn.Linear):
                weight = module.weight.detach().to(torch.float32).contiguous()
                bias = module.bias.detach().to(torch.float32).contiguous()
                qweight, wscale = self._quantize_weight_per_row(weight)
                self.layers.append({"qweight": qweight.to(torch.int32).cpu(), "wscale": wscale.cpu(), "bias": bias.cpu()})

        if len(self.layers) != 4:
            raise RuntimeError(f"expected 4 actor Linear layers, got {len(self.layers)}")

    @staticmethod
    def _quantize_weight_per_row(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        max_abs = weight.abs().amax(dim=1)
        scales = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
        return torch.round(weight / scales[:, None]).clamp(-127, 127).to(torch.int8), scales.to(torch.float32)

    @staticmethod
    def _dynamic_quantize(vector: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        max_abs = vector.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
        return torch.round(vector.detach().cpu() / scale.detach().cpu()).clamp(-127, 127).to(torch.int8), scale.squeeze(-1).detach().cpu().to(torch.float32)

    def _actor_obs(self, obs):
        return torch.cat([obs[group] for group in self.obs_groups], dim=-1)

    def __call__(self, obs):
        x = self.normalizer(self._actor_obs(obs)).detach().cpu()
        for index, layer in enumerate(self.layers):
            qx, x_scale = self._dynamic_quantize(x)
            acc = qx.to(torch.int32) @ layer["qweight"].t()
            x = acc.to(torch.float32) * x_scale[:, None] * layer["wscale"][None, :] + layer["bias"]
            if index < len(self.layers) - 1:
                x = torch.relu(x)
        return x.to(self.device)


def _command_from_args() -> tuple[float, float, float]:
    defaults = {
        "stand": (0.0, 0.0, 0.0),
        "forward": (0.65, 0.0, 0.0),
        "lateral_left": (0.0, 0.45, 0.0),
        "lateral_right": (0.0, -0.45, 0.0),
        "yaw": (0.0, 0.0, 0.55),
    }[args_cli.command]
    return (
        defaults[0] if args_cli.vx is None else args_cli.vx,
        defaults[1] if args_cli.vy is None else args_cli.vy,
        defaults[2] if args_cli.wz is None else args_cli.wz,
    )


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "base_velocity"):
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    base_env = env.unwrapped
    command_term = base_env.command_manager.get_term("base_velocity")
    vx, vy, wz = _command_from_args()

    env = RslRlVecEnvWrapper(env, clip_actions=None)
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(args_cli.checkpoint)

    policy_nn = runner.alg.policy
    policy = runner.get_inference_policy(device=env.unwrapped.device) if args_cli.policy_kind == "fp32" else Esp32StyleInt8Policy(policy_nn)

    obs = env.get_observations()
    robot = base_env.scene["robot"]
    sum_vel = torch.zeros(3, device=base_env.device)
    sum_abs_action = torch.zeros((), device=base_env.device)
    sum_gt1 = torch.zeros((), device=base_env.device)
    samples = 0

    fixed_command = torch.tensor([vx, vy, wz], device=base_env.device).repeat(base_env.num_envs, 1)
    with torch.inference_mode():
        for step in range(args_cli.warmup_steps + args_cli.measure_steps):
            command_term.vel_command_b[:] = fixed_command
            command_term.time_left[:] = 1.0e9
            command_term.is_heading_env[:] = False
            command_term.is_standing_env[:] = False

            raw_actions = policy(obs)
            actions = torch.clamp(raw_actions, -1.0, 1.0) if args_cli.clip_actions else raw_actions
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)

            command_term.vel_command_b[:] = fixed_command
            if step >= args_cli.warmup_steps:
                velocity = torch.stack(
                    (
                        robot.data.root_lin_vel_b[:, 0].mean(),
                        robot.data.root_lin_vel_b[:, 1].mean(),
                        robot.data.root_ang_vel_b[:, 2].mean(),
                    )
                )
                sum_vel += velocity
                sum_abs_action += raw_actions.abs().mean()
                sum_gt1 += (raw_actions.abs() > 1.0).to(torch.float32).mean()
                samples += 1

    mean_vel = sum_vel / samples
    print(
        "RESULT "
        f"policy={args_cli.policy_kind} clip={args_cli.clip_actions} command={args_cli.command} "
        f"target=({vx:.3f},{vy:.3f},{wz:.3f}) "
        f"actual=({mean_vel[0].item():.3f},{mean_vel[1].item():.3f},{mean_vel[2].item():.3f}) "
        f"abs_action={float((sum_abs_action / samples).item()):.3f} "
        f"action_gt1={float((sum_gt1 / samples).item()):.3f}"
    )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
