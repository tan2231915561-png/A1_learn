#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import traceback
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


def _stats_dict(tensor, digits: int = 6) -> dict[str, float]:
    import torch

    values = tensor.detach().reshape(-1).to(torch.float32)
    return {
        "min": round(float(values.min().item()), digits),
        "mean": round(float(values.mean().item()), digits),
        "max": round(float(values.max().item()), digits),
    }


def _terrain_runtime_counts(terrain) -> dict[str, object]:
    import torch

    report = {}
    terrain_levels = getattr(terrain, "terrain_levels", None)
    terrain_types = getattr(terrain, "terrain_types", None)
    if terrain_levels is not None:
        report["terrain_levels"] = _stats_dict(terrain_levels)
        unique_levels, counts = torch.unique(terrain_levels, return_counts=True)
        report["terrain_level_counts"] = {
            int(level.item()): int(count.item()) for level, count in zip(unique_levels.cpu(), counts.cpu())
        }
    else:
        report["terrain_levels"] = None
    if terrain_types is not None:
        report["terrain_types"] = _stats_dict(terrain_types)
        unique_types, counts = torch.unique(terrain_types, return_counts=True)
        report["terrain_type_counts"] = {
            int(level.item()): int(count.item()) for level, count in zip(unique_types.cpu(), counts.cpu())
        }
    else:
        report["terrain_types"] = None
    return report


def _height_profile_for_hf_stairs(cfg, difficulty: float, offsets_m: list[float]) -> dict[str, object] | None:
    import numpy as np
    import isaaclab.terrains as terrain_gen

    hf_stair_types = (
        terrain_gen.HfPyramidStairsTerrainCfg,
        terrain_gen.HfInvertedPyramidStairsTerrainCfg,
    )
    if not isinstance(cfg, hf_stair_types):
        return None

    horizontal_scale = float(cfg.horizontal_scale)
    vertical_scale = float(cfg.vertical_scale)
    width_pixels = int(float(cfg.size[0]) / horizontal_scale)
    length_pixels = int(float(cfg.size[1]) / horizontal_scale)
    step_width = int(float(cfg.step_width) / horizontal_scale)
    step_height_m = float(cfg.step_height_range[0]) + difficulty * (
        float(cfg.step_height_range[1]) - float(cfg.step_height_range[0])
    )
    if bool(getattr(cfg, "inverted", False)):
        step_height_m *= -1.0
    step_height_cells = int(step_height_m / vertical_scale)
    platform_width = int(float(cfg.platform_width) / horizontal_scale)

    heights = np.zeros((width_pixels, length_pixels), dtype=np.int16)
    current_step_height = 0
    start_x, start_y = 0, 0
    stop_x, stop_y = width_pixels, length_pixels
    while (stop_x - start_x) > platform_width and (stop_y - start_y) > platform_width:
        start_x += step_width
        stop_x -= step_width
        start_y += step_width
        stop_y -= step_width
        current_step_height += step_height_cells
        heights[start_x:stop_x, start_y:stop_y] = current_step_height

    center_x = width_pixels // 2
    center_y = length_pixels // 2
    profile = {}
    for offset_m in offsets_m:
        index = int(round(center_x + offset_m / horizontal_scale))
        index = max(0, min(width_pixels - 1, index))
        profile[f"{offset_m:+.2f}m"] = round(float(heights[index, center_y]) * vertical_scale, 6)

    center_height = float(heights[center_x, center_y]) * vertical_scale
    forward_index = min(width_pixels - 1, center_x + max(1, step_width))
    backward_index = max(0, center_x - max(1, step_width))
    forward_height = float(heights[forward_index, center_y]) * vertical_scale
    backward_height = float(heights[backward_index, center_y]) * vertical_scale
    forward_nonflat_height = center_height
    forward_nonflat_offset_m = 0.0
    for index in range(center_x + 1, width_pixels):
        candidate_height = float(heights[index, center_y]) * vertical_scale
        if abs(candidate_height - center_height) > 1.0e-6:
            forward_nonflat_height = candidate_height
            forward_nonflat_offset_m = (index - center_x) * horizontal_scale
            break
    if forward_nonflat_height > center_height:
        command_plus_x_direction = "up_after_center_platform"
    elif forward_nonflat_height < center_height:
        command_plus_x_direction = "down_after_center_platform"
    else:
        command_plus_x_direction = "flat_to_forward_edge"

    return {
        "class": type(cfg).__name__,
        "difficulty": round(float(difficulty), 6),
        "step_height_m": round(float(step_height_cells * vertical_scale), 6),
        "step_width_cells": step_width,
        "platform_width_cells": platform_width,
        "size_pixels": (width_pixels, length_pixels),
        "center_height_m": round(center_height, 6),
        "height_one_step_behind_center_m": round(backward_height, 6),
        "height_one_step_ahead_center_m": round(forward_height, 6),
        "first_forward_nonflat_offset_m": round(forward_nonflat_offset_m, 6),
        "first_forward_nonflat_height_m": round(forward_nonflat_height, 6),
        "command_plus_x_direction": command_plus_x_direction,
        "profile_along_plus_x_from_origin": profile,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose DreamWaQ terrain semantics and height scanner readings.")
    parser.add_argument("--task", default="Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0A1PD20DofLimitHfStairs-v0")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--sensor_steps", type=int, default=3)
    parser.add_argument(
        "--profile_difficulty",
        type=float,
        default=0.05,
        help="Difficulty used to print expected Hf stairs height profiles.",
    )
    parser.add_argument(
        "--profile_offsets",
        default="-3,-2,-1,0,1,2,3",
        help="Comma-separated x offsets from terrain origin, in meters.",
    )
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    env = None

    try:
        import gymnasium as gym
        import torch
        from isaaclab_tasks.utils import parse_env_cfg

        import isaaclab_ext.a1_locomotion  # noqa: F401

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        if args.seed is not None:
            env_cfg.seed = args.seed
        terrain_generator = env_cfg.scene.terrain.terrain_generator
        offsets_m = [float(value.strip()) for value in args.profile_offsets.split(",") if value.strip()]

        terrain_config_report = {}
        stair_profiles = {}
        if terrain_generator is not None:
            for terrain_name, sub_cfg in terrain_generator.sub_terrains.items():
                terrain_config_report[terrain_name] = {
                    "class": type(sub_cfg).__name__,
                    "proportion": getattr(sub_cfg, "proportion", None),
                    "step_height_range": getattr(sub_cfg, "step_height_range", None),
                    "step_width": getattr(sub_cfg, "step_width", None),
                    "platform_width": getattr(sub_cfg, "platform_width", None),
                    "border_width": getattr(sub_cfg, "border_width", None),
                    "inverted": getattr(sub_cfg, "inverted", None),
                    "horizontal_scale": getattr(sub_cfg, "horizontal_scale", None),
                    "vertical_scale": getattr(sub_cfg, "vertical_scale", None),
                    "slope_threshold": getattr(sub_cfg, "slope_threshold", None),
                }
                terrain_config_report[terrain_name] = {
                    key: value for key, value in terrain_config_report[terrain_name].items() if value is not None
                }
                profile = _height_profile_for_hf_stairs(sub_cfg, args.profile_difficulty, offsets_m)
                if profile is not None:
                    stair_profiles[terrain_name] = profile

        print(
            {
                "task": args.task,
                "num_envs": env_cfg.scene.num_envs,
                "seed": env_cfg.seed,
                "terrain": {
                    "max_init_terrain_level": env_cfg.scene.terrain.max_init_terrain_level,
                    "num_rows": terrain_generator.num_rows if terrain_generator is not None else None,
                    "num_cols": terrain_generator.num_cols if terrain_generator is not None else None,
                    "curriculum": terrain_generator.curriculum if terrain_generator is not None else None,
                    "difficulty_range": terrain_generator.difficulty_range if terrain_generator is not None else None,
                    "horizontal_scale": terrain_generator.horizontal_scale if terrain_generator is not None else None,
                    "vertical_scale": terrain_generator.vertical_scale if terrain_generator is not None else None,
                    "slope_threshold": terrain_generator.slope_threshold if terrain_generator is not None else None,
                    "details": terrain_config_report,
                },
                "hf_stair_profiles": stair_profiles,
            },
            flush=True,
        )

        print({"stage": "creating_env"}, flush=True)
        env = gym.make(args.task, cfg=env_cfg)
        print({"stage": "created_env"}, flush=True)
        try:
            base_env = env.unwrapped
            print({"stage": "unwrapped_env"}, flush=True)
            robot = base_env.scene["robot"]
            terrain = base_env.scene["terrain"]
            height_scanner = base_env.scene["height_scanner"]
            print({"stage": "scene_terms_loaded"}, flush=True)
            print({"pre_reset_runtime": _terrain_runtime_counts(terrain)}, flush=True)

            action_dim = base_env.action_manager.total_action_dim
            zero_actions = torch.zeros((base_env.num_envs, action_dim), dtype=torch.float32, device=base_env.device)
            env.reset()
            print({"stage": "env_reset"}, flush=True)
            print({"post_reset_runtime": _terrain_runtime_counts(terrain)}, flush=True)
            with torch.inference_mode():
                for _ in range(max(0, args.sensor_steps)):
                    env.step(zero_actions)
            print({"stage": "sensor_steps_complete", "sensor_steps": args.sensor_steps}, flush=True)

            env_origins = base_env.scene.env_origins
            local_root_pos = robot.data.root_pos_w - env_origins
            ray_hits_z = height_scanner.data.ray_hits_w[..., 2]
            base_height_relative = robot.data.root_pos_w[:, 2] - torch.mean(ray_hits_z, dim=1)
            ray_hits_local_z = ray_hits_z - env_origins[:, 2].unsqueeze(-1)
            report = {
                "runtime": {
                    "num_envs": base_env.num_envs,
                    **_terrain_runtime_counts(terrain),
                    "env_origin_z": _stats_dict(env_origins[:, 2]),
                    "local_root_z": _stats_dict(local_root_pos[:, 2]),
                    "ray_hit_world_z": _stats_dict(ray_hits_z),
                    "ray_hit_local_z": _stats_dict(ray_hits_local_z),
                    "base_height_relative_mean_ray": _stats_dict(base_height_relative),
                    "base_height_target": env_cfg.rewards.base_height_l2.params.get("target_height"),
                    "base_height_reward_weight": env_cfg.rewards.base_height_l2.weight,
                }
            }
            print(report, flush=True)
            print({"stage": "diagnosis_complete"}, flush=True)
        except BaseException as exc:
            print({"stage": "runtime_diagnosis_failed", "exception": repr(exc)}, flush=True)
            traceback.print_exc()
            return 1
    finally:
        if env is not None:
            env.close()
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
