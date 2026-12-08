#!/usr/bin/env python3
from __future__ import annotations

import argparse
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Construct and one-update smoke test for DreamWaQ.")
    parser.add_argument("--task", default="Gogo-A1-DreamWaQ-Rough-v0")
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    env = None

    try:
        import gymnasium as gym
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.utils import parse_env_cfg
        from rsl_rl.runners import OnPolicyRunner

        import isaaclab_ext.a1_locomotion  # noqa: F401

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, args)
        agent_cfg.num_steps_per_env = 2
        agent_cfg.max_iterations = 1
        agent_cfg.save_interval = 999999
        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)

        obs = env.get_observations().to(agent_cfg.device)
        for _ in range(agent_cfg.num_steps_per_env):
            actions = runner.alg.act(obs)
            obs, rewards, dones, extras = env.step(actions.to(env.device))
            obs, rewards, dones = obs.to(agent_cfg.device), rewards.to(agent_cfg.device), dones.to(agent_cfg.device)
            runner.alg.process_env_step(obs, rewards, dones, extras)
        runner.alg.compute_returns(obs)
        loss_dict = runner.alg.update()
        print("DreamWaQ smoke losses:", {key: round(float(value), 6) for key, value in loss_dict.items()}, flush=True)
    finally:
        if env is not None:
            env.close()
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
