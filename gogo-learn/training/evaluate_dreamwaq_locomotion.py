#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", Path(__file__).resolve().parents[2] / "IsaacLab"))
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

from isaaclab.app import AppLauncher

import cli_args


CANONICAL_FOOT_BODY_NAMES = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
FEET_ORDER = ["FL", "FR", "RL", "RR"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate DreamWaQ command tracking without rendering.")
    parser.add_argument("--task", default="Gogo-A1-DreamWaQ-Warmup-Play-v0")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--metrics_warmup_steps", type=int, default=0,
                        help="Exclude these initial steps from the additional steady_state diagnostics.")
    parser.add_argument("--seed", type=int, default=None, help="Seed environment and terrain generation for repeatable evals.")
    parser.add_argument("--command_x", type=float, default=0.35)
    parser.add_argument("--command_y", type=float, default=0.0)
    parser.add_argument("--command_yaw", type=float, default=0.0)
    parser.add_argument("--terrain_rows", type=int, default=None)
    parser.add_argument("--terrain_cols", type=int, default=None)
    parser.add_argument("--terrain_difficulty_min", type=float, default=None)
    parser.add_argument("--terrain_difficulty_max", type=float, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument(
        "--terrain_types",
        default=None,
        help="Comma-separated sub-terrain names to keep for terrain-type ablations.",
    )
    parser.add_argument(
        "--disable_actuator_gains",
        action="store_true",
        help="Disable startup actuator gain randomization for dynamics ablations.",
    )
    parser.add_argument(
        "--nominal_dynamics",
        action="store_true",
        help="Use nominal actuator gains, friction, restitution, and base mass for dynamics ablations.",
    )
    parser.add_argument(
        "--privileged_velocity",
        action="store_true",
        help="Bypass CENet velocity with privileged body velocity to diagnose AdaBoot/CENet mismatch.",
    )
    parser.add_argument(
        "--sample_actions",
        action="store_true",
        help="Sample from the policy distribution instead of using deterministic inference.",
    )
    parser.add_argument(
        "--clip_policy_actions",
        type=float,
        default=None,
        help="Clamp policy outputs to +/- this value for action-saturation diagnostics only.",
    )
    parser.add_argument(
        "--report_failures",
        action="store_true",
        help="Print per-env terrain metadata for environments that terminate during the rollout.",
    )
    parser.add_argument(
        "--max_failure_reports",
        type=int,
        default=16,
        help="Maximum number of per-env failures to print when --report_failures is set.",
    )
    parser.add_argument(
        "--diagnose_foot_clearance",
        action="store_true",
        help="Report raw DreamWaQ Table-I foot-clearance statistics using the height scanner.",
    )
    parser.add_argument(
        "--desired_foot_clearance",
        type=float,
        default=0.08,
        help="Desired terrain-relative foot clearance used for --diagnose_foot_clearance.",
    )
    parser.add_argument(
        "--diagnose_base_height",
        action="store_true",
        help="Report terrain-relative base-height statistics using the height scanner.",
    )
    parser.add_argument(
        "--diagnose_joint_limits",
        action="store_true",
        help="Report soft joint-position limit violation using the DreamWaQ/IsaacLab dof_pos_limits formula.",
    )
    parser.add_argument(
        "--base_height_reference_targets",
        default="0.25,0.30,0.36",
        help="Comma-separated reference targets for --diagnose_base_height MSE checks.",
    )
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not 0 <= args.metrics_warmup_steps < args.steps:
        parser.error("--metrics_warmup_steps must be nonnegative and less than --steps")

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    env = None

    try:
        import gymnasium as gym
        import torch
        import isaaclab.utils.math as math_utils
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.utils import parse_env_cfg
        from rsl_rl.runners import OnPolicyRunner

        import isaaclab_ext.a1_locomotion  # noqa: F401
        from gogo_learn.dreamwaq.evaluation_metrics import (
            body_tracking_velocity,
            com_to_support_center_body_xy,
            configure_fixed_velocity_command,
            first_episode_body_displacement,
            first_episode_valid_mask,
            foot_contact_gait_diagnostics,
            foot_stance_widths_body_yaw,
            load_fractions,
            load_weighted_support_center_xy,
            locomotion_window_diagnostics,
            masked_tensor_mean,
            masked_yaw_drift,
            valid_load_fraction_mean,
            validate_body_masses,
            vertical_foot_loads,
            whole_body_com,
        )
        from training.isaaclab_train import _gogo_verify_a1_motor_runtime

        if not args.checkpoint:
            raise ValueError("--checkpoint is required")

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        if args.seed is not None:
            env_cfg.seed = args.seed
        terrain_generator = getattr(env_cfg.scene.terrain, "terrain_generator", None)
        if terrain_generator is not None:
            if args.terrain_rows is not None:
                terrain_generator.num_rows = args.terrain_rows
            if args.terrain_cols is not None:
                terrain_generator.num_cols = args.terrain_cols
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

        events_cfg = getattr(env_cfg, "events", None)
        if events_cfg is not None and (args.disable_actuator_gains or args.nominal_dynamics):
            if hasattr(events_cfg, "actuator_gains"):
                events_cfg.actuator_gains = None
        if events_cfg is not None and args.nominal_dynamics:
            if getattr(events_cfg, "base_com", None) is not None:
                events_cfg.base_com = None
            if getattr(events_cfg, "add_base_mass", None) is not None:
                events_cfg.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
            if getattr(events_cfg, "physics_material", None) is not None:
                events_cfg.physics_material.params["static_friction_range"] = (1.0, 1.0)
                events_cfg.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
                events_cfg.physics_material.params["restitution_range"] = (0.0, 0.0)
        agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, args)
        # Restore history timing and the privileged critic before building buffers.
        from gogo_learn.dreamwaq.checkpoint import apply_checkpoint_history
        loaded = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        apply_checkpoint_history(loaded, args.checkpoint, env_cfg, agent_cfg.policy)
        configure_fixed_velocity_command(
            env_cfg.commands.base_velocity, (args.command_x, args.command_y, args.command_yaw),
        )
        env = gym.make(args.task, cfg=env_cfg)
        _gogo_verify_a1_motor_runtime(env, args.task)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        print("[INFO] Evaluation vector environment ready", flush=True)

        if agent_cfg.class_name in {"DreamWaQOnPolicyRunner", "DreamWaQAMPOnPolicyRunner"}:
            # DreamWaQ uses one combined actor/critic module.  RSL-RL 4's generic
            # actor/critic converter cannot reconstruct this legacy contract.
            from gogo_learn.dreamwaq.model import DreamWaQActorCritic

            policy_cfg = agent_cfg.policy.to_dict()
            policy_cfg.pop("class_name", None)
            policy_nn = DreamWaQActorCritic(
                env.get_observations(),
                agent_cfg.obs_groups,
                env.num_actions,
                **policy_cfg,
            ).to(env.unwrapped.device)
            state_dict = loaded.get("model_state_dict")
            if not isinstance(state_dict, dict):
                raise ValueError("DreamWaQ checkpoint has no model_state_dict")
            policy_nn.load_state_dict(state_dict, strict=True)
            policy_nn.eval()
            policy = policy_nn.act_inference
        else:
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
            print("[INFO] Evaluation runner ready", flush=True)
            # 评估只恢复策略权重；不要要求训练侧 optimizer/AMP 专家数据存在。
            runner.load(args.checkpoint, load_optimizer=False)
            policy_nn = runner.alg.policy
            policy = runner.get_inference_policy(device=env.unwrapped.device)
        print(f"[INFO] Evaluation checkpoint loaded: {args.checkpoint}", flush=True)

        base_env = env.unwrapped
        robot = base_env.scene["robot"]
        contact_sensor = base_env.scene.sensors["contact_forces"]
        foot_body_ids, foot_body_names = robot.find_bodies(CANONICAL_FOOT_BODY_NAMES, preserve_order=True)
        contact_foot_ids, contact_foot_names = contact_sensor.find_bodies(
            CANONICAL_FOOT_BODY_NAMES,
            preserve_order=True,
        )
        if foot_body_names != CANONICAL_FOOT_BODY_NAMES or contact_foot_names != CANONICAL_FOOT_BODY_NAMES:
            raise RuntimeError(
                "canonical foot order mismatch: "
                f"expected={CANONICAL_FOOT_BODY_NAMES}, robot={foot_body_names}, contact_sensor={contact_foot_names}"
            )
        body_masses = robot.root_physx_view.get_masses().to(device=robot.data.body_com_pos_w.device)
        validate_body_masses(body_masses)
        print("[INFO] Evaluation support metrics ready", flush=True)
        # 先完成 IsaacLab 的初始随机化，再记录位移起点；否则起点可能仍是 clone 网格位置。
        env.reset()
        command = base_env.command_manager.get_command("base_velocity")
        fixed_command = torch.tensor(
            [args.command_x, args.command_y, args.command_yaw],
            dtype=command.dtype,
            device=command.device,
        )

        command[:] = fixed_command
        start_pos = robot.data.root_pos_w[:, :2].clone()
        velocity_samples = []
        angular_velocity_samples = []
        world_velocity_samples = []
        root_yaw_samples = []
        root_rpy_samples = []
        command_samples = []
        action_samples = []
        reward_samples = []
        reward_valid_samples = []
        done_samples = []
        nonfinite_reward_count = 0
        nonfinite_reward_terms: dict[str, int] = {}
        torque_samples = []
        cenet_samples = []
        cenet_velocity_samples = []
        cenet_velocity_target_samples = []
        foot_vertical_load_samples = []
        foot_load_fraction_samples = []
        whole_body_com_height_samples = []
        support_offset_body_xy_samples = []
        valid_support_samples = []
        front_stance_width_samples = []
        rear_stance_width_samples = []
        foot_centerline_crossing_samples = []
        foot_clearance_samples = []
        foot_height_error_samples = []
        foot_speed_xy_samples = []
        low_clearance_fraction_samples = []
        base_height_samples = []
        joint_limit_sum_samples = []
        joint_limit_max_samples = []
        done_count = torch.zeros(base_env.num_envs, dtype=torch.int64, device=base_env.device)
        first_done_step = torch.full((base_env.num_envs,), -1, dtype=torch.int64, device=base_env.device)
        first_done_level = torch.full((base_env.num_envs,), -1, dtype=torch.int64, device=base_env.device)
        first_done_type = torch.full((base_env.num_envs,), -1, dtype=torch.int64, device=base_env.device)
        first_done_local_pos = torch.zeros((base_env.num_envs, 3), dtype=torch.float32, device=base_env.device)
        first_done_rpy = torch.zeros((base_env.num_envs, 3), dtype=torch.float32, device=base_env.device)
        first_done_foot_clearance = torch.zeros((base_env.num_envs,), dtype=torch.float32, device=base_env.device)
        first_done_foot_height_error = torch.zeros((base_env.num_envs,), dtype=torch.float32, device=base_env.device)
        first_done_low_clearance_fraction = torch.zeros((base_env.num_envs,), dtype=torch.float32, device=base_env.device)
        first_done_base_height = torch.zeros((base_env.num_envs,), dtype=torch.float32, device=base_env.device)
        first_done_joint_limit_sum = torch.zeros((base_env.num_envs,), dtype=torch.float32, device=base_env.device)
        first_done_joint_limit_max = torch.zeros((base_env.num_envs,), dtype=torch.float32, device=base_env.device)
        terrain = base_env.scene["terrain"]

        height_scanner = None
        if args.diagnose_foot_clearance or args.diagnose_base_height:
            height_scanner = base_env.scene["height_scanner"]

        def foot_clearance_stats() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if height_scanner is None:
                zeros = torch.zeros(base_env.num_envs, dtype=torch.float32, device=base_env.device)
                return zeros, zeros, zeros, zeros
            foot_pos_w = robot.data.body_pos_w[:, foot_body_ids, :]
            foot_vel_w = robot.data.body_lin_vel_w[:, foot_body_ids, :]
            ray_hits_w = height_scanner.data.ray_hits_w
            foot_xy = foot_pos_w[..., :2]
            ray_xy = ray_hits_w[..., :2]
            nearest_ray_ids = torch.argmin(
                torch.sum(torch.square(foot_xy.unsqueeze(2) - ray_xy.unsqueeze(1)), dim=-1),
                dim=-1,
            )
            ray_z = ray_hits_w[..., 2].unsqueeze(1).expand(-1, foot_pos_w.shape[1], -1)
            terrain_z = torch.gather(ray_z, dim=2, index=nearest_ray_ids.unsqueeze(-1)).squeeze(-1)
            clearance = foot_pos_w[..., 2] - terrain_z
            height_error = torch.square(float(args.desired_foot_clearance) - foot_pos_w[..., 2] + terrain_z)
            speed_xy = torch.linalg.norm(foot_vel_w[..., :2], dim=-1)
            table_i_penalty = torch.sum(height_error * speed_xy, dim=1)
            mean_height_error = torch.mean(height_error, dim=1)
            mean_speed_xy = torch.mean(speed_xy, dim=1)
            low_clearance_fraction = torch.mean(
                (clearance < float(args.desired_foot_clearance)).to(torch.float32),
                dim=1,
            )
            return table_i_penalty, mean_height_error, mean_speed_xy, low_clearance_fraction

        def base_height_relative() -> torch.Tensor:
            if height_scanner is None:
                return torch.zeros(base_env.num_envs, dtype=torch.float32, device=base_env.device)
            mean_terrain_height = torch.mean(height_scanner.data.ray_hits_w[..., 2], dim=1)
            return robot.data.root_pos_w[:, 2] - mean_terrain_height

        def joint_limit_violation_stats() -> tuple[torch.Tensor, torch.Tensor]:
            lower_limits = robot.data.soft_joint_pos_limits[:, :, 0]
            upper_limits = robot.data.soft_joint_pos_limits[:, :, 1]
            joint_pos = robot.data.joint_pos
            violation = torch.clamp(lower_limits - joint_pos, min=0.0) + torch.clamp(joint_pos - upper_limits, min=0.0)
            return torch.sum(violation, dim=1), torch.max(violation, dim=1).values

        base_height_reference_targets = []
        if args.diagnose_base_height:
            try:
                base_height_reference_targets = [
                    float(value.strip()) for value in args.base_height_reference_targets.split(",") if value.strip()
                ]
            except ValueError as exc:
                raise ValueError("--base_height_reference_targets must be a comma-separated float list") from exc

        print(f"[INFO] Evaluation rollout starting: steps={args.steps}", flush=True)
        with torch.inference_mode():
            for step in range(args.steps):
                command[:] = fixed_command
                obs = env.get_observations().to(agent_cfg.device)
                command_samples.append(command[:, :3].detach().clone())
                pre_step_local_pos = robot.data.root_pos_w - base_env.scene.env_origins
                pre_step_roll, pre_step_pitch, pre_step_yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
                pre_step_rpy = torch.stack((pre_step_roll, pre_step_pitch, pre_step_yaw), dim=-1)
                pre_step_levels = getattr(terrain, "terrain_levels", None)
                pre_step_types = getattr(terrain, "terrain_types", None)
                (
                    pre_step_foot_clearance_penalty,
                    pre_step_foot_height_error,
                    _pre_step_foot_speed_xy,
                    pre_step_low_clearance_fraction,
                ) = foot_clearance_stats()
                pre_step_base_height = base_height_relative()
                pre_step_joint_limit_sum, pre_step_joint_limit_max = joint_limit_violation_stats()
                pre_step_world_velocity = robot.data.root_lin_vel_w[:, :2].detach().clone()
                pre_step_angular_velocity = robot.data.root_ang_vel_b.detach().clone()
                pre_step_body_velocity = body_tracking_velocity(
                    robot.data.root_lin_vel_b, pre_step_angular_velocity,
                ).detach().clone()
                if args.sample_actions:
                    actions = policy_nn.act(obs)
                elif args.privileged_velocity:
                    privileged_velocity = policy_nn.get_critic_velocity_target(obs)
                    use_estimator_mask = torch.zeros(
                        privileged_velocity.shape[0],
                        1,
                        dtype=torch.bool,
                        device=privileged_velocity.device,
                    )
                    actions = policy_nn.compute_action_mean(
                        obs,
                        deterministic_cenet=True,
                        privileged_velocity=privileged_velocity,
                        use_estimator_mask=use_estimator_mask,
                    )
                else:
                    actions = policy(obs)
                cenet_output = getattr(policy_nn, "_last_cenet_output", None)
                if cenet_output is not None:
                    cenet_samples.append(torch.cat((cenet_output.velocity, cenet_output.context), dim=-1).detach().clone())
                    cenet_velocity_samples.append(
                        policy_nn.get_raw_cenet_velocity(cenet_output.velocity).detach().clone()
                    )
                    cenet_velocity_target_samples.append(
                        policy_nn.get_raw_critic_velocity_target(obs).detach().clone()
                    )
                if args.clip_policy_actions is not None:
                    actions = torch.clamp(actions, -float(args.clip_policy_actions), float(args.clip_policy_actions))
                _, rewards, dones, _ = env.step(actions.to(env.device))
                if not torch.allclose(command, fixed_command.expand_as(command), atol=1.0e-6, rtol=0):
                    raise RuntimeError("environment changed the fixed evaluation command during step/reset")
                # 用 reset 前的世界速度积分，避免终止后 IsaacLab 自动 reset 污染位置差分。
                world_velocity_samples.append(pre_step_world_velocity)
                root_yaw_samples.append(pre_step_yaw.detach().clone())
                root_rpy_samples.append(pre_step_rpy.detach().clone())
                torque = robot.data.applied_torque
                done_flat = dones.to(dtype=torch.bool).flatten()
                reward_flat = rewards.detach().reshape(-1)
                if reward_flat.numel() != done_flat.numel():
                    raise RuntimeError(
                        "evaluation reward shape does not match environment count: "
                        f"rewards={tuple(rewards.shape)}, num_envs={done_flat.numel()}"
                    )
                finite_reward = torch.isfinite(reward_flat)
                nonfinite_reward_count += int((~finite_reward).sum().item())
                if not bool(finite_reward.all()):
                    step_reward = base_env.reward_manager._step_reward.detach()
                    for term_idx, term_name in enumerate(base_env.reward_manager.active_terms):
                        bad_term_count = int((~torch.isfinite(step_reward[:, term_idx])).sum().item())
                        if bad_term_count:
                            nonfinite_reward_terms[term_name] = (
                                nonfinite_reward_terms.get(term_name, 0) + bad_term_count
                            )
                foot_net_forces_w = contact_sensor.data.net_forces_w[:, contact_foot_ids, :]
                foot_pos_w = robot.data.body_pos_w[:, foot_body_ids, :]
                body_com_pos_w = robot.data.body_com_pos_w
                root_quat_w = robot.data.root_quat_w
                foot_vertical_load = vertical_foot_loads(foot_net_forces_w)
                foot_load_fraction, load_fraction_valid = load_fractions(foot_vertical_load)
                whole_body_com_w = whole_body_com(body_com_pos_w, body_masses, validate_masses=False)
                support_center_xy_w, support_center_valid = load_weighted_support_center_xy(
                    foot_pos_w,
                    foot_vertical_load,
                )
                support_offset_body_xy = com_to_support_center_body_xy(
                    whole_body_com_w,
                    support_center_xy_w,
                    root_quat_w,
                )
                support_valid = load_fraction_valid & support_center_valid
                front_stance_width, rear_stance_width, foot_centerline_crossing = foot_stance_widths_body_yaw(
                    foot_pos_w,
                    robot.data.root_pos_w,
                    root_quat_w,
                )
                finite_step_data = (
                    torch.isfinite(obs["policy"]).all()
                    & torch.isfinite(actions).all()
                    & torch.isfinite(robot.data.root_state_w).all()
                    & torch.isfinite(robot.data.joint_pos).all()
                    & torch.isfinite(robot.data.joint_vel).all()
                    & torch.isfinite(torque).all()
                    & torch.isfinite(foot_net_forces_w).all()
                    & torch.isfinite(foot_pos_w).all()
                    & torch.isfinite(body_com_pos_w).all()
                    & torch.isfinite(root_quat_w).all()
                    & torch.isfinite(foot_vertical_load).all()
                    & torch.isfinite(foot_load_fraction).all()
                    & torch.isfinite(whole_body_com_w).all()
                    & torch.isfinite(support_center_xy_w).all()
                    & torch.isfinite(support_offset_body_xy).all()
                )
                if not bool(finite_step_data.item()):
                    raise RuntimeError(f"non-finite evaluation data at step {step}")
                command[:] = fixed_command
                policy_nn.reset(done_flat)
                velocity_samples.append(pre_step_body_velocity)
                angular_velocity_samples.append(pre_step_angular_velocity)
                action_samples.append(actions.detach().clone())
                reward_samples.append(reward_flat.clone())
                reward_valid_samples.append(finite_reward.clone())
                done_samples.append(done_flat.detach().clone())
                torque_samples.append(torque.detach().clone())
                foot_vertical_load_samples.append(foot_vertical_load.detach().clone())
                foot_load_fraction_samples.append(foot_load_fraction.detach().clone())
                whole_body_com_height_samples.append(whole_body_com_w[:, 2].detach().clone())
                support_offset_body_xy_samples.append(support_offset_body_xy.detach().clone())
                valid_support_samples.append(support_valid.detach().clone())
                front_stance_width_samples.append(front_stance_width.detach().clone())
                rear_stance_width_samples.append(rear_stance_width.detach().clone())
                foot_centerline_crossing_samples.append(foot_centerline_crossing.detach().clone())
                if args.diagnose_foot_clearance:
                    (
                        foot_clearance_penalty,
                        foot_height_error,
                        foot_speed_xy,
                        low_clearance_fraction,
                    ) = foot_clearance_stats()
                    foot_clearance_samples.append(foot_clearance_penalty.detach().clone())
                    foot_height_error_samples.append(foot_height_error.detach().clone())
                    foot_speed_xy_samples.append(foot_speed_xy.detach().clone())
                    low_clearance_fraction_samples.append(low_clearance_fraction.detach().clone())
                if args.diagnose_base_height:
                    base_height_samples.append(base_height_relative().detach().clone())
                if args.diagnose_joint_limits:
                    joint_limit_sum, joint_limit_max = joint_limit_violation_stats()
                    joint_limit_sum_samples.append(joint_limit_sum.detach().clone())
                    joint_limit_max_samples.append(joint_limit_max.detach().clone())
                first_done_mask = done_flat & (first_done_step < 0)
                first_done_env_ids = torch.nonzero(first_done_mask, as_tuple=False).flatten()
                if first_done_env_ids.numel() > 0:
                    first_done_step[first_done_env_ids] = step + 1
                    if pre_step_levels is not None:
                        first_done_level[first_done_env_ids] = pre_step_levels[first_done_env_ids].to(dtype=torch.int64)
                    if pre_step_types is not None:
                        first_done_type[first_done_env_ids] = pre_step_types[first_done_env_ids].to(dtype=torch.int64)
                    first_done_local_pos[first_done_env_ids] = pre_step_local_pos[first_done_env_ids]
                    first_done_rpy[first_done_env_ids] = pre_step_rpy[first_done_env_ids]
                    first_done_foot_clearance[first_done_env_ids] = pre_step_foot_clearance_penalty[first_done_env_ids]
                    first_done_foot_height_error[first_done_env_ids] = pre_step_foot_height_error[first_done_env_ids]
                    first_done_low_clearance_fraction[first_done_env_ids] = pre_step_low_clearance_fraction[
                        first_done_env_ids
                    ]
                    first_done_base_height[first_done_env_ids] = pre_step_base_height[first_done_env_ids]
                    first_done_joint_limit_sum[first_done_env_ids] = pre_step_joint_limit_sum[first_done_env_ids]
                    first_done_joint_limit_max[first_done_env_ids] = pre_step_joint_limit_max[first_done_env_ids]
                done_count += done_flat.to(dtype=torch.int64)

        print("[INFO] Evaluation rollout complete", flush=True)
        velocities = torch.stack(velocity_samples)
        commands = torch.stack(command_samples)
        actions = torch.stack(action_samples)
        rewards = torch.stack(reward_samples)
        reward_finite = torch.stack(reward_valid_samples)
        done_values = torch.stack(done_samples)
        metric_sample_valid_values = first_episode_valid_mask(done_values)
        reward_valid = reward_finite & metric_sample_valid_values
        torques = torch.stack(torque_samples)
        world_velocities = torch.stack(world_velocity_samples)
        root_yaws = torch.stack(root_yaw_samples)
        root_rpy_values = torch.stack(root_rpy_samples)
        steady_state_diagnostics = locomotion_window_diagnostics(
            velocities, torch.stack(angular_velocity_samples), root_rpy_values, metric_sample_valid_values,
            step_dt=base_env.step_dt, warmup_steps=args.metrics_warmup_steps,
        )
        initial_yaw = root_yaws[0]
        masked_world_velocities = torch.where(
            metric_sample_valid_values.unsqueeze(-1),
            world_velocities,
            torch.zeros_like(world_velocities),
        )
        integrated_displacement = masked_world_velocities.sum(dim=0) * base_env.step_dt
        displacement = integrated_displacement
        body_integrated_displacement = first_episode_body_displacement(
            world_velocities,
            metric_sample_valid_values,
            step_dt=base_env.step_dt,
            initial_yaw=initial_yaw,
        )
        episode_seconds = args.steps * base_env.step_dt

        def mean_std(values: torch.Tensor) -> tuple[float, float]:
            return float(values.mean().item()), float(values.std(unbiased=False).item())

        valid_velocities = velocities[metric_sample_valid_values]
        valid_commands = commands[metric_sample_valid_values]
        valid_actions = actions[metric_sample_valid_values]
        valid_torques = torques[metric_sample_valid_values]
        valid_world_velocities = world_velocities[metric_sample_valid_values]
        if valid_velocities.numel() == 0:
            raise RuntimeError("evaluation has no samples before the first termination")
        vx_mean, vx_std = mean_std(valid_velocities[:, 0])
        vy_mean, vy_std = mean_std(valid_velocities[:, 1])
        wz_mean, wz_std = mean_std(valid_velocities[:, 2])
        cmd_x_mean, cmd_x_std = mean_std(valid_commands[:, 0])
        cmd_y_mean, cmd_y_std = mean_std(valid_commands[:, 1])
        cmd_yaw_mean, cmd_yaw_std = mean_std(valid_commands[:, 2])
        valid_rewards = rewards[reward_valid]
        first_episode_sample_count = int(metric_sample_valid_values.sum().item())
        first_episode_sample_fraction = first_episode_sample_count / float(rewards.numel())
        if valid_rewards.numel() > 0:
            reward_mean, reward_std = mean_std(valid_rewards)
            reward_valid_fraction = float(valid_rewards.numel()) / float(first_episode_sample_count)
        else:
            reward_mean, reward_std = float("nan"), float("nan")
            reward_valid_fraction = 0.0
        action_abs_mean, action_abs_std = mean_std(torch.abs(valid_actions))
        torque_abs_mean, torque_abs_std = mean_std(torch.abs(valid_torques))
        foot_vertical_load_values = torch.stack(foot_vertical_load_samples)
        foot_load_fraction_values = torch.stack(foot_load_fraction_samples)
        whole_body_com_height_values = torch.stack(whole_body_com_height_samples)
        support_offset_body_xy_values = torch.stack(support_offset_body_xy_samples)
        valid_support_values = torch.stack(valid_support_samples)
        front_stance_width_values = torch.stack(front_stance_width_samples)
        rear_stance_width_values = torch.stack(rear_stance_width_samples)
        foot_centerline_crossing_values = torch.stack(foot_centerline_crossing_samples)
        foot_vertical_load_mean, has_valid_metric_samples = masked_tensor_mean(
            foot_vertical_load_values,
            metric_sample_valid_values,
        )
        valid_support_metric_values = valid_support_values & metric_sample_valid_values
        foot_load_fraction_mean, has_valid_load_fraction = valid_load_fraction_mean(
            foot_load_fraction_values,
            valid_support_metric_values,
        )
        whole_body_com_height_mean, _ = masked_tensor_mean(
            whole_body_com_height_values,
            metric_sample_valid_values,
        )
        valid_support_fraction, _ = masked_tensor_mean(
            valid_support_values.to(torch.float32),
            metric_sample_valid_values,
        )
        valid_support_offsets = support_offset_body_xy_values[valid_support_metric_values]
        valid_front_widths = front_stance_width_values[metric_sample_valid_values]
        valid_rear_widths = rear_stance_width_values[metric_sample_valid_values]
        valid_crossings = foot_centerline_crossing_values[metric_sample_valid_values]
        valid_root_rpy = root_rpy_values[metric_sample_valid_values]
        has_valid_metric_samples_value = bool(has_valid_metric_samples.item())
        has_valid_support_samples_value = bool(has_valid_load_fraction.item())
        support_offset_mean = None
        support_offset_std = None
        support_offset_abs_p95 = None
        roll_abs_mean = None
        roll_abs_p95 = None
        pitch_abs_mean = None
        pitch_abs_p95 = None
        if valid_support_offsets.numel() > 0:
            support_offset_mean = valid_support_offsets.mean(dim=0)
            support_offset_std = valid_support_offsets.std(dim=0, unbiased=False)
            support_offset_abs_p95 = torch.quantile(valid_support_offsets.abs(), 0.95, dim=0)
        if valid_root_rpy.numel() > 0:
            root_rpy_abs = valid_root_rpy.abs()
            roll_abs_mean = root_rpy_abs[:, 0].mean()
            roll_abs_p95 = torch.quantile(root_rpy_abs[:, 0], 0.95)
            pitch_abs_mean = root_rpy_abs[:, 1].mean()
            pitch_abs_p95 = torch.quantile(root_rpy_abs[:, 1], 0.95)
        if not has_valid_metric_samples_value:
            support_metric_status = "no_valid_metric_samples"
        elif not has_valid_support_samples_value:
            support_metric_status = "no_valid_support_samples"
        else:
            support_metric_status = "ok"
        support_diagnostics = {
            "feet_order": FEET_ORDER,
            "support_metric_status": support_metric_status,
            "foot_vertical_load_mean_n": (
                {
                    foot: round(float(value.item()), 6)
                    for foot, value in zip(FEET_ORDER, foot_vertical_load_mean, strict=True)
                }
                if has_valid_metric_samples_value
                else None
            ),
            "front_load_fraction_mean": (
                round(float(foot_load_fraction_mean[0].item()), 6) if has_valid_support_samples_value else None
            ),
            "rear_load_fraction_mean": (
                round(float(foot_load_fraction_mean[1].item()), 6) if has_valid_support_samples_value else None
            ),
            "left_load_fraction_mean": (
                round(float(foot_load_fraction_mean[2].item()), 6) if has_valid_support_samples_value else None
            ),
            "right_load_fraction_mean": (
                round(float(foot_load_fraction_mean[3].item()), 6) if has_valid_support_samples_value else None
            ),
            "whole_body_com_height_mean_m": (
                round(float(whole_body_com_height_mean.item()), 6) if has_valid_metric_samples_value else None
            ),
            "base_roll_abs_mean_rad": None if roll_abs_mean is None else round(float(roll_abs_mean.item()), 6),
            "base_roll_abs_p95_rad": None if roll_abs_p95 is None else round(float(roll_abs_p95.item()), 6),
            "base_pitch_abs_mean_rad": None if pitch_abs_mean is None else round(float(pitch_abs_mean.item()), 6),
            "base_pitch_abs_p95_rad": None if pitch_abs_p95 is None else round(float(pitch_abs_p95.item()), 6),
            "com_to_support_center_body_xy_mean_m": (
                None if support_offset_mean is None else [round(float(value.item()), 6) for value in support_offset_mean]
            ),
            "com_to_support_center_body_xy_std_m": (
                None if support_offset_std is None else [round(float(value.item()), 6) for value in support_offset_std]
            ),
            "com_to_support_center_body_xy_abs_p95_m": (
                None
                if support_offset_abs_p95 is None
                else [round(float(value.item()), 6) for value in support_offset_abs_p95]
            ),
            "valid_support_fraction": (
                round(float(valid_support_fraction.item()), 6) if has_valid_metric_samples_value else None
            ),
            "front_stance_width_mean_m": (
                round(float(valid_front_widths.mean().item()), 6) if valid_front_widths.numel() else None
            ),
            "front_stance_width_p05_m": (
                round(float(torch.quantile(valid_front_widths, 0.05).item()), 6)
                if valid_front_widths.numel()
                else None
            ),
            "rear_stance_width_mean_m": (
                round(float(valid_rear_widths.mean().item()), 6) if valid_rear_widths.numel() else None
            ),
            "rear_stance_width_p05_m": (
                round(float(torch.quantile(valid_rear_widths, 0.05).item()), 6)
                if valid_rear_widths.numel()
                else None
            ),
            "foot_centerline_crossing_fraction": (
                round(float(valid_crossings.to(torch.float32).mean().item()), 6)
                if valid_crossings.numel()
                else None
            ),
        }
        cenet_abs_mean = None
        cenet_abs_max = None
        cenet_velocity_diagnostics = {}
        if cenet_samples:
            cenet_values = torch.stack(cenet_samples)[metric_sample_valid_values]
            cenet_abs_mean = round(float(torch.abs(cenet_values).mean().item()), 6)
            cenet_abs_max = round(float(torch.abs(cenet_values).max().item()), 6)
        if cenet_velocity_samples:
            cenet_velocity_values = torch.stack(cenet_velocity_samples)[metric_sample_valid_values]
            cenet_velocity_targets = torch.stack(cenet_velocity_target_samples)[metric_sample_valid_values]
            cenet_velocity_error = cenet_velocity_values - cenet_velocity_targets
            mse_xyz = torch.mean(torch.square(cenet_velocity_error), dim=0)
            mae_xyz = torch.mean(torch.abs(cenet_velocity_error), dim=0)
            bias_xyz = torch.mean(cenet_velocity_error, dim=0)
            cenet_velocity_diagnostics = {
                "cenet_velocity_mse_xyz": [round(float(value), 8) for value in mse_xyz],
                "cenet_velocity_mae_xyz": [round(float(value), 8) for value in mae_xyz],
                "cenet_velocity_bias_xyz": [round(float(value), 8) for value in bias_xyz],
                "cenet_velocity_mse_mean": round(float(mse_xyz.mean().item()), 8),
            }
        foot_diagnostics = {}
        base_height_diagnostics = {}
        joint_limit_diagnostics = {}
        if args.diagnose_foot_clearance and foot_clearance_samples:
            foot_clearance_values = torch.stack(foot_clearance_samples)[metric_sample_valid_values]
            foot_height_error_values = torch.stack(foot_height_error_samples)[metric_sample_valid_values]
            foot_speed_xy_values = torch.stack(foot_speed_xy_samples)[metric_sample_valid_values]
            low_clearance_values = torch.stack(low_clearance_fraction_samples)[metric_sample_valid_values]
            foot_clearance_mean, foot_clearance_std = mean_std(foot_clearance_values)
            foot_height_error_mean, foot_height_error_std = mean_std(foot_height_error_values)
            foot_speed_xy_mean, foot_speed_xy_std = mean_std(foot_speed_xy_values)
            low_clearance_mean, low_clearance_std = mean_std(low_clearance_values)
            foot_diagnostics = {
                "foot_clearance_table_i_penalty_mean": round(foot_clearance_mean, 8),
                "foot_clearance_table_i_penalty_std": round(foot_clearance_std, 8),
                "foot_clearance_table_i_penalty_max": round(float(foot_clearance_values.max().item()), 8),
                "foot_height_error_mean": round(foot_height_error_mean, 8),
                "foot_height_error_std": round(foot_height_error_std, 8),
                "foot_speed_xy_mean": round(foot_speed_xy_mean, 6),
                "foot_speed_xy_std": round(foot_speed_xy_std, 6),
                "low_clearance_fraction_mean": round(low_clearance_mean, 6),
                "low_clearance_fraction_std": round(low_clearance_std, 6),
            }
        if args.diagnose_base_height and base_height_samples:
            base_height_values = torch.stack(base_height_samples)[metric_sample_valid_values]
            base_height_mean, base_height_std = mean_std(base_height_values)
            reward_cfg = getattr(env_cfg.rewards, "base_height_l2", None)
            reward_target = None
            if reward_cfg is not None:
                reward_target = reward_cfg.params.get("target_height")
            mse_to_refs = {}
            abs_error_to_refs = {}
            for target in base_height_reference_targets:
                target_values = base_height_values - target
                target_key = f"{target:.3f}"
                mse_to_refs[target_key] = round(float(torch.mean(torch.square(target_values)).item()), 8)
                abs_error_to_refs[target_key] = round(float(torch.mean(torch.abs(target_values)).item()), 6)
            base_height_diagnostics = {
                "base_height_reward_target": reward_target,
                "base_height_relative_mean": round(base_height_mean, 6),
                "base_height_relative_std": round(base_height_std, 6),
                "base_height_relative_min": round(float(base_height_values.min().item()), 6),
                "base_height_relative_max": round(float(base_height_values.max().item()), 6),
                "base_height_mse_to_refs": mse_to_refs,
                "base_height_abs_error_to_refs": abs_error_to_refs,
            }
        if args.diagnose_joint_limits and joint_limit_sum_samples:
            joint_limit_sum_values = torch.stack(joint_limit_sum_samples)[metric_sample_valid_values]
            joint_limit_max_values = torch.stack(joint_limit_max_samples)[metric_sample_valid_values]
            joint_limit_sum_mean, joint_limit_sum_std = mean_std(joint_limit_sum_values)
            joint_limit_max_mean, joint_limit_max_std = mean_std(joint_limit_max_values)
            joint_limit_diagnostics = {
                "joint_limit_violation_sum_mean": round(joint_limit_sum_mean, 8),
                "joint_limit_violation_sum_std": round(joint_limit_sum_std, 8),
                "joint_limit_violation_sum_max": round(float(joint_limit_sum_values.max().item()), 8),
                "joint_limit_violation_max_joint_mean": round(joint_limit_max_mean, 8),
                "joint_limit_violation_max_joint_std": round(joint_limit_max_std, 8),
                "joint_limit_violation_max_joint_max": round(float(joint_limit_max_values.max().item()), 8),
                "joint_limit_violation_fraction_any": round(
                    float(torch.mean((joint_limit_sum_values > 0.0).to(torch.float32)).item()),
                    6,
                ),
            }
        dx_mean, dx_std = mean_std(displacement[:, 0])
        dy_mean, dy_std = mean_std(displacement[:, 1])
        integrated_dx_mean, integrated_dx_std = mean_std(integrated_displacement[:, 0])
        integrated_dy_mean, integrated_dy_std = mean_std(integrated_displacement[:, 1])
        integrated_forward_body_mean, integrated_forward_body_std = mean_std(body_integrated_displacement[:, 0])
        integrated_lateral_body_mean, integrated_lateral_body_std = mean_std(body_integrated_displacement[:, 1])
        integrated_lateral_body_abs_mean = float(body_integrated_displacement[:, 1].abs().mean().item())
        world_vx_mean, world_vx_std = mean_std(valid_world_velocities[:, 0])
        world_vy_mean, world_vy_std = mean_std(valid_world_velocities[:, 1])
        yaw_start_mean, _ = mean_std(root_yaws[0])
        last_valid_step = metric_sample_valid_values.to(torch.int64).sum(dim=0).clamp(min=1) - 1
        yaw_end = root_yaws.gather(dim=0, index=last_valid_step.unsqueeze(0)).squeeze(0)
        yaw_end_mean, _ = mean_std(yaw_end)
        yaw_delta, yaw_valid = masked_yaw_drift(root_yaws, metric_sample_valid_values)
        yaw_delta_mean = float(yaw_delta[yaw_valid].mean().item()) if bool(yaw_valid.any()) else None
        first_episode_durations = metric_sample_valid_values.sum(dim=0).to(torch.float32) * base_env.step_dt
        first_episode_duration_mean, first_episode_duration_std = mean_std(first_episode_durations)
        done_rate = float(done_count.sum().item()) / float(args.steps * base_env.num_envs)
        envs_with_done = int((done_count > 0).sum().item())
        done_by_level = {}
        done_by_type = {}
        done_envs = done_count > 0
        done_with_level = done_envs & (first_done_level >= 0)
        done_with_type = done_envs & (first_done_type >= 0)
        for level in torch.unique(first_done_level[done_with_level]).tolist():
            mask = done_with_level & (first_done_level == int(level))
            done_by_level[int(level)] = int(mask.sum().item())
        for terrain_type in torch.unique(first_done_type[done_with_type]).tolist():
            mask = done_with_type & (first_done_type == int(terrain_type))
            done_by_type[int(terrain_type)] = int(mask.sum().item())

        summary = {
            "schema": "dreamwaq_locomotion_evaluation/v3",
            "metric_corrections": "wz uses root_ang_vel_b.z; yaw delta sums wrapped adjacent differences",
            "fixed_command_locked": True,
            "sample_scope": "first_episode_until_termination",
            "task": args.task,
            "checkpoint": args.checkpoint,
            "num_envs": args.num_envs,
            "steps": args.steps,
            "seed": args.seed,
            "seconds": round(episode_seconds, 3),
            "first_episode_duration_mean_s": round(first_episode_duration_mean, 4),
            "first_episode_duration_std_s": round(first_episode_duration_std, 4),
            "first_episode_sample_fraction": round(first_episode_sample_fraction, 6),
            "command_x_mean": round(cmd_x_mean, 4),
            "command_x_std": round(cmd_x_std, 4),
            "command_y_mean": round(cmd_y_mean, 4),
            "command_y_std": round(cmd_y_std, 4),
            "command_yaw_mean": round(cmd_yaw_mean, 4),
            "command_yaw_std": round(cmd_yaw_std, 4),
            "privileged_velocity": bool(args.privileged_velocity),
            "sample_actions": bool(args.sample_actions),
            "clip_policy_actions": args.clip_policy_actions,
            "terrain_rows": getattr(terrain_generator, "num_rows", None),
            "terrain_cols": getattr(terrain_generator, "num_cols", None),
            "terrain_difficulty_range": getattr(terrain_generator, "difficulty_range", None),
            "terrain_types": list(getattr(terrain_generator, "sub_terrains", {}).keys()),
            "nominal_dynamics": bool(args.nominal_dynamics),
            "disable_actuator_gains": bool(args.disable_actuator_gains),
            "base_vx_mean": round(vx_mean, 4),
            "base_vx_std": round(vx_std, 4),
            "base_vy_mean": round(vy_mean, 4),
            "base_vy_std": round(vy_std, 4),
            "base_wz_mean": round(wz_mean, 4),
            "base_wz_std": round(wz_std, 4),
            "final_dx_mean": round(dx_mean, 4),
            "final_dx_std": round(dx_std, 4),
            "final_dy_mean": round(dy_mean, 4),
            "final_dy_std": round(dy_std, 4),
            "integrated_dx_mean": round(integrated_dx_mean, 4),
            "integrated_dx_std": round(integrated_dx_std, 4),
            "integrated_dy_mean": round(integrated_dy_mean, 4),
            "integrated_dy_std": round(integrated_dy_std, 4),
            "integrated_forward_body_mean": round(integrated_forward_body_mean, 4),
            "integrated_forward_body_std": round(integrated_forward_body_std, 4),
            "integrated_lateral_body_mean": round(integrated_lateral_body_mean, 4),
            "integrated_lateral_body_std": round(integrated_lateral_body_std, 4),
            "integrated_lateral_body_abs_mean": round(integrated_lateral_body_abs_mean, 4),
            "world_vx_mean": round(world_vx_mean, 4),
            "world_vx_std": round(world_vx_std, 4),
            "world_vy_mean": round(world_vy_mean, 4),
            "world_vy_std": round(world_vy_std, 4),
            "root_yaw_start_mean_rad": round(yaw_start_mean, 4),
            "root_yaw_end_mean_rad": round(yaw_end_mean, 4),
            "root_yaw_delta_mean_rad": round(yaw_delta_mean, 6) if yaw_delta_mean is not None else None,
            "steady_state": steady_state_diagnostics,
            "gait_contacts": foot_contact_gait_diagnostics(
                foot_vertical_load_values, metric_sample_valid_values,
                step_dt=base_env.step_dt, warmup_steps=args.metrics_warmup_steps,
            ),
            "reward_mean": round(reward_mean, 4),
            "reward_std": round(reward_std, 4),
            "reward_valid_fraction": round(reward_valid_fraction, 6),
            "nonfinite_reward_count": nonfinite_reward_count,
            "nonfinite_reward_terms": nonfinite_reward_terms,
            "action_abs_mean": round(action_abs_mean, 4),
            "action_abs_std": round(action_abs_std, 4),
            "torque_abs_mean": round(torque_abs_mean, 4),
            "torque_abs_std": round(torque_abs_std, 4),
            "torque_abs_max": round(float(torch.abs(valid_torques).max().item()), 4),
            **support_diagnostics,
            "cenet_abs_mean": cenet_abs_mean,
            "cenet_abs_max": cenet_abs_max,
            **cenet_velocity_diagnostics,
            "done_rate_per_step_env": round(done_rate, 6),
            "envs_with_done": envs_with_done,
            "done_by_terrain_level": done_by_level,
            "done_by_terrain_type": done_by_type,
            "done_with_first_metadata": int(done_with_level.sum().item()),
            "done_missing_first_metadata": int((done_envs & (first_done_step < 0)).sum().item()),
            **foot_diagnostics,
            **base_height_diagnostics,
            **joint_limit_diagnostics,
        }
        if args.summary_json is not None:
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            args.summary_json.write_text(
                json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        print(summary, flush=True)
        if args.report_failures and envs_with_done:
            failure_envs = torch.nonzero(done_count > 0, as_tuple=False).flatten()
            failure_rows = []
            terrain_size = getattr(terrain_generator, "size", None)
            half_size_x = float(terrain_size[0]) * 0.5 if terrain_size is not None else None
            half_size_y = float(terrain_size[1]) * 0.5 if terrain_size is not None else None
            for env_id_tensor in failure_envs[: args.max_failure_reports]:
                env_id = int(env_id_tensor.item())
                final_local_pos = robot.data.root_pos_w[env_id] - base_env.scene.env_origins[env_id]
                first_local_x = float(first_done_local_pos[env_id, 0].item())
                first_local_y = float(first_done_local_pos[env_id, 1].item())
                edge_margin_x = half_size_x - abs(first_local_x) if half_size_x is not None else None
                edge_margin_y = half_size_y - abs(first_local_y) if half_size_y is not None else None
                failure_rows.append(
                    {
                        "env": env_id,
                        "done_count": int(done_count[env_id].item()),
                        "first_done_step": int(first_done_step[env_id].item()),
                        "first_done_level": int(first_done_level[env_id].item()),
                        "first_done_type": int(first_done_type[env_id].item()),
                        "first_done_local_x": round(first_local_x, 4),
                        "first_done_local_y": round(first_local_y, 4),
                        "first_done_local_z": round(float(first_done_local_pos[env_id, 2].item()), 4),
                        "first_done_edge_margin_x": None if edge_margin_x is None else round(edge_margin_x, 4),
                        "first_done_edge_margin_y": None if edge_margin_y is None else round(edge_margin_y, 4),
                        "first_done_roll": round(float(first_done_rpy[env_id, 0].item()), 4),
                        "first_done_pitch": round(float(first_done_rpy[env_id, 1].item()), 4),
                        "first_done_yaw": round(float(first_done_rpy[env_id, 2].item()), 4),
                        "first_done_foot_clearance_penalty": round(
                            float(first_done_foot_clearance[env_id].item()), 8
                        ),
                        "first_done_foot_height_error": round(
                            float(first_done_foot_height_error[env_id].item()), 8
                        ),
                        "first_done_low_clearance_fraction": round(
                            float(first_done_low_clearance_fraction[env_id].item()), 4
                        ),
                        "first_done_base_height_relative": round(
                            float(first_done_base_height[env_id].item()), 6
                        ),
                        "first_done_joint_limit_violation_sum": round(
                            float(first_done_joint_limit_sum[env_id].item()), 8
                        ),
                        "first_done_joint_limit_violation_max": round(
                            float(first_done_joint_limit_max[env_id].item()), 8
                        ),
                        "final_local_x": round(float(final_local_pos[0].item()), 4),
                        "final_local_y": round(float(final_local_pos[1].item()), 4),
                        "final_local_z": round(float(final_local_pos[2].item()), 4),
                    }
                )
            print({"failure_reports": failure_rows}, flush=True)
    except BaseException as exc:
        print(f"[ERROR] Evaluation failed before shutdown: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
