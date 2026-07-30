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


def _round_list(values, ndigits: int = 6):
    return [round(float(value), ndigits) for value in values]


def main() -> int:
    parser = argparse.ArgumentParser(description="Runtime audit for DreamWaQ A1 action/joint/sensor mappings.")
    parser.add_argument("--task", default="Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairs-Play-v0")
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--terrain_types", default=None)
    parser.add_argument("--terrain_difficulty_min", type=float, default=None)
    parser.add_argument("--terrain_difficulty_max", type=float, default=None)
    parser.add_argument("--output", default=None, help="Optional JSON output path for the audit result.")
    parser.add_argument("--trace_output", default=None, help="Optional line-oriented trace path for debugging.")
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    env = None

    def trace(message: str) -> None:
        if args.trace_output:
            with Path(args.trace_output).open("a", encoding="utf-8") as stream:
                stream.write(message + "\n")

    try:
        import gymnasium as gym
        import torch
        from isaaclab_tasks.utils import parse_env_cfg

        import isaaclab_ext.a1_locomotion  # noqa: F401

        trace("parse_env_cfg:start")
        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        trace("parse_env_cfg:done")
        if args.seed is not None:
            env_cfg.seed = args.seed

        terrain_generator = getattr(env_cfg.scene.terrain, "terrain_generator", None)
        if terrain_generator is not None:
            difficulty_args = (args.terrain_difficulty_min, args.terrain_difficulty_max)
            if any(value is not None for value in difficulty_args):
                if any(value is None for value in difficulty_args):
                    raise ValueError("--terrain_difficulty_min and --terrain_difficulty_max must be set together")
                terrain_generator.difficulty_range = (args.terrain_difficulty_min, args.terrain_difficulty_max)
            if args.terrain_types:
                requested_terrains = [name.strip() for name in args.terrain_types.split(",") if name.strip()]
                missing_terrains = [name for name in requested_terrains if name not in terrain_generator.sub_terrains]
                if missing_terrains:
                    raise ValueError(f"Unknown terrain types: {missing_terrains}")
                terrain_generator.sub_terrains = {
                    name: terrain_generator.sub_terrains[name] for name in requested_terrains
                }

        trace("gym_make:start")
        env = gym.make(args.task, cfg=env_cfg)
        trace("gym_make:done")
        trace("reset:start")
        env.reset()
        trace("reset:done")
        base_env = env.unwrapped
        robot = base_env.scene["robot"]
        terrain = base_env.scene["terrain"]
        height_scanner = base_env.scene.sensors.get("height_scanner")

        trace("action_manager:start")
        action_terms = {
            "names": list(base_env.action_manager.active_terms),
            "total_action_dim": int(base_env.action_manager.total_action_dim),
            "term_dims": [int(value) for value in base_env.action_manager.action_term_dim],
        }
        trace("action_manager:done")
        zeros = torch.zeros((base_env.num_envs, base_env.action_manager.total_action_dim), device=base_env.device)
        processed_zero = {}
        processed_one = {}
        trace("actions_processed:skipped")
        expected_public_default = {
            "FL_hip_joint": 0.1,
            "RL_hip_joint": 0.1,
            "FR_hip_joint": -0.1,
            "RR_hip_joint": -0.1,
            "FL_thigh_joint": 0.8,
            "RL_thigh_joint": 1.0,
            "FR_thigh_joint": 0.8,
            "RR_thigh_joint": 1.0,
            "FL_calf_joint": -1.5,
            "RL_calf_joint": -1.5,
            "FR_calf_joint": -1.5,
            "RR_calf_joint": -1.5,
        }
        runtime_default_by_name = {
            name: round(float(value), 6)
            for name, value in zip(robot.joint_names, robot.data.default_joint_pos[0].detach().cpu().tolist(), strict=True)
        }
        default_mismatch = {
            name: {
                "expected": expected,
                "actual": runtime_default_by_name.get(name),
            }
            for name, expected in expected_public_default.items()
            if runtime_default_by_name.get(name) != round(float(expected), 6)
        }

        foot_order = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        foot_body_ids, foot_body_names = robot.find_bodies(foot_order, preserve_order=True)

        trace("defaults_and_feet:done")
        scanner_info = None
        if height_scanner is not None:
            for _ in range(4):
                env.step(zeros)
            ray_hits = height_scanner.data.ray_hits_w
            finite_mask = torch.isfinite(ray_hits[..., 2])
            terrain_height = ray_hits[..., 2]
            terrain_height_finite = terrain_height[finite_mask]
            base_height_relative = robot.data.root_pos_w[:, 2] - torch.mean(terrain_height, dim=1)
            scanner_info = {
                "finite_fraction": round(float(finite_mask.float().mean().item()), 6),
                "ray_z_min": round(float(terrain_height_finite.min().item()), 6),
                "ray_z_max": round(float(terrain_height_finite.max().item()), 6),
                "base_height_relative_first_envs": _round_list(base_height_relative.detach().cpu().tolist()),
            }

        trace("scanner:done")
        terrain_info = {
            "terrain_levels": getattr(terrain, "terrain_levels", None),
            "terrain_types": getattr(terrain, "terrain_types", None),
        }
        for key, value in list(terrain_info.items()):
            if value is not None:
                terrain_info[key] = [int(item) for item in value.detach().cpu().tolist()]

        result = {
            "task": args.task,
            "num_envs": base_env.num_envs,
            "joint_names": list(robot.joint_names),
            "body_names_sample": list(robot.body_names),
            "default_joint_pos_first_env": _round_list(robot.data.default_joint_pos[0].detach().cpu().tolist()),
            "runtime_default_by_name": runtime_default_by_name,
            "public_default_mismatch": default_mismatch,
            "soft_joint_pos_limits_first_env": [
                _round_list(pair) for pair in robot.data.soft_joint_pos_limits[0].detach().cpu().tolist()
            ],
            "action_terms": action_terms,
            "processed_zero_action": processed_zero,
            "processed_one_action": processed_one,
            "foot_body_order": {
                "requested": foot_order,
                "ids": [int(value) for value in foot_body_ids],
                "names": list(foot_body_names),
            },
            "terrain": terrain_info,
            "height_scanner": scanner_info,
        }
        trace("result:built")
        if args.output:
            Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            trace("result:written")
        print(result, flush=True)
        trace("result:printed")
    finally:
        if env is not None:
            env.close()
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
