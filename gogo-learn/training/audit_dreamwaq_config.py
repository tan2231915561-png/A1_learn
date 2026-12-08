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
    parser = argparse.ArgumentParser(description="Print the paper-critical DreamWaQ task configuration.")
    parser.add_argument("--task", default="Gogo-A1-DreamWaQ-FromScratchPaperLike-v0")
    parser.add_argument("--num_envs", type=int, default=16)
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        from isaaclab_tasks.utils import parse_env_cfg

        import isaaclab_ext.a1_locomotion  # noqa: F401

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, args)

        terrain_generator = env_cfg.scene.terrain.terrain_generator
        sub_terrains = terrain_generator.sub_terrains if terrain_generator is not None else {}
        terrain_details = {}
        for name, cfg in sub_terrains.items():
            terrain_details[name] = {
                "class": type(cfg).__name__,
                "proportion": getattr(cfg, "proportion", None),
                "step_height_range": getattr(cfg, "step_height_range", None),
                "step_width": getattr(cfg, "step_width", None),
                "platform_width": getattr(cfg, "platform_width", None),
                "border_width": getattr(cfg, "border_width", None),
                "horizontal_scale": getattr(cfg, "horizontal_scale", None),
                "vertical_scale": getattr(cfg, "vertical_scale", None),
                "slope_threshold": getattr(cfg, "slope_threshold", None),
            }
            terrain_details[name] = {
                key: value for key, value in terrain_details[name].items() if value is not None
            }
        rewards = env_cfg.rewards
        events = env_cfg.events
        commands = env_cfg.commands.base_velocity
        actuators = getattr(env_cfg.scene.robot, "actuators", {})
        terrain_curriculum = getattr(env_cfg.curriculum, "terrain_levels", None)

        print(
            {
                "task": args.task,
                "entry_env_class": "DreamWaQPositiveRewardEnv",
                "num_envs": env_cfg.scene.num_envs,
                "policy_terms": list(env_cfg.observations.policy.__dict__.keys()),
                "critic_terms": list(env_cfg.observations.critic.__dict__.keys()),
                "policy_history_length": env_cfg.observations.policy.history_length,
                "command_ranges": {
                    "lin_vel_x": commands.ranges.lin_vel_x,
                    "lin_vel_y": commands.ranges.lin_vel_y,
                    "ang_vel_z": commands.ranges.ang_vel_z,
                    "resampling_time_range": commands.resampling_time_range,
                    "heading_command": commands.heading_command,
                    "rel_standing_envs": commands.rel_standing_envs,
                },
                "terrain": {
                    "num_rows": terrain_generator.num_rows if terrain_generator is not None else None,
                    "num_cols": terrain_generator.num_cols if terrain_generator is not None else None,
                    "difficulty_range": terrain_generator.difficulty_range if terrain_generator is not None else None,
                    "max_init_terrain_level": env_cfg.scene.terrain.max_init_terrain_level,
                    "proportions": {
                        name: getattr(cfg, "proportion", None) for name, cfg in sub_terrains.items()
                    },
                    "details": terrain_details,
                    "curriculum_term": (
                        terrain_curriculum.func.__name__ if terrain_curriculum is not None else None
                    ),
                },
                "events": {
                    "physics_material": events.physics_material is not None,
                    "add_base_mass": events.add_base_mass is not None,
                    "base_com": events.base_com is not None,
                    "actuator_gains": events.actuator_gains is not None,
                    "base_external_force_torque": events.base_external_force_torque is not None,
                    "push_robot": events.push_robot is not None,
                },
                "reward_weights": {
                    "track_lin_vel_xy_exp": rewards.track_lin_vel_xy_exp.weight,
                    "track_ang_vel_z_exp": rewards.track_ang_vel_z_exp.weight,
                    "lin_vel_z_l2": rewards.lin_vel_z_l2.weight,
                    "ang_vel_xy_l2": rewards.ang_vel_xy_l2.weight,
                    "flat_orientation_l2": rewards.flat_orientation_l2.weight,
                    "dof_acc_l2": rewards.dof_acc_l2.weight,
                    "dof_torques_l2": rewards.dof_torques_l2.weight,
                    "action_rate_l2": rewards.action_rate_l2.weight,
                    "feet_air_time": rewards.feet_air_time.weight,
                    "base_height_l2": rewards.base_height_l2.weight,
                    "termination_penalty": rewards.termination_penalty.weight,
                    "dof_pos_limits": rewards.dof_pos_limits.weight,
                    "joint_power": rewards.joint_power.weight,
                    "action_smoothness": rewards.action_smoothness.weight,
                    "power_distribution": rewards.power_distribution.weight,
                },
                "base_height_params": rewards.base_height_l2.params,
                "action": {
                    "joint_pos_scale": env_cfg.actions.joint_pos.scale,
                    "decimation": env_cfg.decimation,
                    "sim_dt": env_cfg.sim.dt,
                    "env_step_dt": env_cfg.decimation * env_cfg.sim.dt,
                },
                "actuators": {
                    name: {
                        "class": type(actuator).__name__,
                        "stiffness": getattr(actuator, "stiffness", None),
                        "damping": getattr(actuator, "damping", None),
                        "effort_limit": getattr(actuator, "effort_limit", None),
                        "saturation_effort": getattr(actuator, "saturation_effort", None),
                        "velocity_limit": getattr(actuator, "velocity_limit", None),
                    }
                    for name, actuator in actuators.items()
                },
                "robot": {
                    "soft_joint_pos_limit_factor": getattr(
                        env_cfg.scene.robot,
                        "soft_joint_pos_limit_factor",
                        None,
                    ),
                },
                "ppo": {
                    "seed": agent_cfg.seed,
                    "num_steps_per_env": agent_cfg.num_steps_per_env,
                    "max_iterations": agent_cfg.max_iterations,
                    "save_interval": agent_cfg.save_interval,
                    "experiment_name": agent_cfg.experiment_name,
                    "init_noise_std": agent_cfg.policy.init_noise_std,
                    "actor_cenet_mode": getattr(agent_cfg.policy, "actor_cenet_mode", None),
                    "cenet_sample_velocity": getattr(agent_cfg.policy, "cenet_sample_velocity", None),
                    "learning_rate": agent_cfg.algorithm.learning_rate,
                    "entropy_coef": agent_cfg.algorithm.entropy_coef,
                    "desired_kl": agent_cfg.algorithm.desired_kl,
                    "cenet_estimation_coef": agent_cfg.algorithm.cenet_estimation_coef,
                    "cenet_reconstruction_coef": agent_cfg.algorithm.cenet_reconstruction_coef,
                    "cenet_kl_beta": agent_cfg.algorithm.cenet_kl_beta,
                    "cenet_reconstruction_target": getattr(
                        agent_cfg.algorithm,
                        "cenet_reconstruction_target",
                        None,
                    ),
                    "adaboot": agent_cfg.algorithm.adaboot,
                },
            },
            flush=True,
        )
    finally:
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
