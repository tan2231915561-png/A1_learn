#!/usr/bin/env python3
"""运行 DreamWaQ+AMP 的小规模真实环境和终止帧故障注入验收。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "D:/NVIDIA/IsaacLab"))
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

from isaaclab.app import AppLauncher


def _force_low_root_state(base_env) -> None:
    """把根部放到地面附近，下一次环境步应触发 base-contact。"""
    import torch

    robot = base_env.scene["robot"]
    root_state = robot.data.root_state_w.clone()
    root_state[:, :3] = base_env.scene.env_origins
    # 直接穿入地面一小段，确保 trunk 接触传感器在下一环境步有非零力。
    root_state[:, 2] -= 0.20
    root_state[:, 3:7] = torch.tensor((0.0, 0.0, 0.0, 1.0), device=base_env.device)
    root_state[:, 7:] = 0.0
    robot.write_root_state_to_sim(root_state)
    base_env.scene.write_data_to_sim()
    base_env.sim.step(render=False)
    base_env.scene.update(dt=base_env.physics_dt)


def _force_base_contact_termination(base_env):
    """临时把 base_contact term 置为真，稳定验证 reset 生命周期。"""
    import torch

    manager = base_env.termination_manager
    term_cfg = manager.get_term_cfg("base_contact")
    original_func = term_cfg.func

    def always_contact(env, **_kwargs):
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    term_cfg.func = always_contact

    def restore() -> None:
        term_cfg.func = original_func

    return restore


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Gogo-A1-PACE-DreamWaQ-AMP-v0")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--force-terminal", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    env = None
    result = {
        "task": args.task,
        "num_envs": args.num_envs,
        "force_terminal": bool(args.force_terminal),
        "termination_term": "base_contact",
        "injection": "termination_manager" if args.force_terminal else "none",
        "done_count": 0,
        "terminal_mask_count": 0,
        "terminal_vs_post_reset_max": 0.0,
        "amp_state_shape": None,
        "amp_state_observation_diff_max": 0.0,
        "nonfinite_count": 0,
        "status": "FAIL",
    }
    try:
        import gymnasium as gym
        import torch
        from isaaclab_tasks.utils import parse_env_cfg

        import isaaclab_ext.a1_locomotion  # noqa: F401

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        env_cfg.seed = 42
        print("[AMP_SMOKE] creating environment", flush=True)
        env = gym.make(args.task, cfg=env_cfg)
        print("[AMP_SMOKE] resetting environment", flush=True)
        env.reset()
        print("[AMP_SMOKE] environment reset", flush=True)
        base_env = env.unwrapped
        initial_observation = base_env.observation_manager.compute()
        direct_amp_state = base_env.get_amp_observations()
        observed_amp_state = initial_observation["amp_state"]
        result["amp_state_shape"] = list(observed_amp_state.shape)
        result["amp_state_observation_diff_max"] = float(
            torch.abs(observed_amp_state - direct_amp_state).max().item()
        )
        restore_termination = lambda: None
        if args.force_terminal:
            print("[AMP_SMOKE] forcing low root state", flush=True)
            _force_low_root_state(base_env)
            print("[AMP_SMOKE] low root state written", flush=True)
            restore_termination = _force_base_contact_termination(base_env)

        actions = torch.zeros(
            base_env.num_envs,
            base_env.action_manager.total_action_dim,
            device=base_env.device,
        )
        for _ in range(max(int(args.steps), 1)):
            print("[AMP_SMOKE] stepping", flush=True)
            obs, _, terminated, truncated, extras = env.step(actions)
            print("[AMP_SMOKE] step complete", flush=True)
            done = (terminated | truncated).to(torch.bool)
            terminal_state = extras.get("amp_terminal_state")
            terminal_mask = extras.get("amp_terminal_mask")
            amp_state = obs["amp_state"]
            direct_amp_state = base_env.get_amp_observations()
            result["amp_state_observation_diff_max"] = max(
                result["amp_state_observation_diff_max"],
                float(torch.abs(amp_state - direct_amp_state).max().item()),
            )
            tensors = [amp_state, terminated, truncated]
            if terminal_state is not None:
                tensors.append(terminal_state)
            result["nonfinite_count"] += sum(
                int((~torch.isfinite(value)).sum().item()) for value in tensors if torch.is_tensor(value)
            )
            if terminal_state is not None and terminal_mask is not None:
                terminal_mask = terminal_mask.to(torch.bool)
                result["done_count"] += int(done.sum().item())
                result["terminal_mask_count"] += int(terminal_mask.sum().item())
                if done.any():
                    difference = torch.abs(terminal_state[done] - amp_state[done]).max()
                    result["terminal_vs_post_reset_max"] = max(
                        result["terminal_vs_post_reset_max"], float(difference.item())
                    )
                if bool(torch.any(done & ~terminal_mask)):
                    raise RuntimeError("done environment missing AMP terminal mask")
            if args.force_terminal and bool(done.any()):
                break
        result["status"] = "PASS" if result["nonfinite_count"] == 0 and (
            not args.force_terminal or result["done_count"] > 0
        ) else "FAIL"
        restore_termination()
    finally:
        print("[AMP_SMOKE] closing", flush=True)
        if env is not None:
            env.close()

    payload = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    simulation_app.close()
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
