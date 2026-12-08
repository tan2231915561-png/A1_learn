#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))
TRAIN_SCRIPT = ISAACLAB / "scripts/reinforcement_learning/rsl_rl/train.py"
RSL_RL_SCRIPT_DIR = TRAIN_SCRIPT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default) not in {"0", "false", "False", "no", "No"}


def _gogo_restore_migrated_checkpoint_contract(env_cfg, agent_cfg, checkpoint_path) -> None:
    """Restore model structure without reverting the corrected training timing."""
    import torch
    from gogo_learn.dreamwaq.checkpoint import apply_checkpoint_history

    saved = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
    if "privileged_critic_contract" in saved:
        apply_checkpoint_history(saved, checkpoint_path, env_cfg, agent_cfg.policy, restore_history=False)


def _env_float_pair(name: str, default: tuple[float, float]) -> tuple[float, float]:
    value = os.environ.get(name)
    if not value:
        return default
    parts = [part.strip() for part in value.replace(":", ",").split(",") if part.strip()]
    if len(parts) != 2:
        raise ValueError(f"{name} must contain two comma-separated floats, got {value!r}")
    return float(parts[0]), float(parts[1])


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return default if value is None or value == "" else float(value)


def _parse_finite_float(name: str, value: str, *, minimum: float | None = None) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a finite float, got {value!r}") from exc
    if not math.isfinite(parsed) or (minimum is not None and parsed < minimum):
        suffix = f" >= {minimum}" if minimum is not None else ""
        raise ValueError(f"{name} must be finite{suffix}, got {value!r}")
    return parsed


def _parse_fixed_command(value: str) -> tuple[float, float, float]:
    parts = [part.strip() for part in value.replace(":", ",").split(",") if part.strip()]
    if len(parts) != 3:
        raise ValueError("GOGO_FIXED_COMMAND must contain vx,vy,yaw")
    return tuple(_parse_finite_float("GOGO_FIXED_COMMAND", part) for part in parts)  # type: ignore[return-value]


def _gogo_apply_amp_diagnostic_overrides(agent_cfg) -> None:
    """Apply opt-in AMP coefficient/command overrides to one training run."""

    enabled = os.environ.get("GOGO_AMP_ENABLED")
    if enabled is not None:
        if enabled.strip().lower() not in {"0", "1", "false", "true", "off", "on"}:
            raise ValueError("GOGO_AMP_ENABLED must be 0/1, false/true, or off/on")
        if not hasattr(agent_cfg.algorithm, "amp_enabled"):
            raise ValueError("GOGO_AMP_ENABLED is only valid for an AMP algorithm")
        agent_cfg.algorithm.amp_enabled = enabled.strip().lower() in {"1", "true", "on"}

    reward_mode = os.environ.get("GOGO_AMP_REWARD_MODE")
    if reward_mode is not None and reward_mode != "":
        if not hasattr(agent_cfg.algorithm, "amp_reward_mode"):
            raise ValueError("GOGO_AMP_REWARD_MODE is only valid for an AMP algorithm")
        reward_mode = reward_mode.strip().lower()
        if reward_mode not in {"lerp", "additive", "weighted"}:
            raise ValueError("GOGO_AMP_REWARD_MODE must be 'lerp', 'additive' or 'weighted'")
        if reward_mode == "weighted" and not hasattr(agent_cfg.algorithm, "amp_style_reward_weight"):
            raise ValueError("weighted AMP rewards require the DreamWaQ AMP algorithm")
        agent_cfg.algorithm.amp_reward_mode = reward_mode
        if reward_mode == "additive":
            print("[INFO] AMP reward mode: additive (final_reward = task_reward + amp_reward)", flush=True)
        else:
            print(f"[INFO] AMP reward mode: {reward_mode}", flush=True)

    for env_name, field in (("GOGO_AMP_TASK_REWARD_WEIGHT", "amp_task_reward_weight"),
                            ("GOGO_AMP_STYLE_REWARD_WEIGHT", "amp_style_reward_weight")):
        value = os.environ.get(env_name)
        if value:
            if not hasattr(agent_cfg.algorithm, field):
                raise ValueError(f"{env_name} requires the DreamWaQ AMP algorithm")
            setattr(agent_cfg.algorithm, field, _parse_finite_float(env_name, value, minimum=0.0))
    if getattr(agent_cfg.algorithm, "amp_reward_mode", "lerp") == "weighted":
        print("[INFO] AMP independent reward mix: "
              f"task={agent_cfg.algorithm.amp_task_reward_weight:.6g}, "
              f"amp={agent_cfg.algorithm.amp_style_reward_weight:.6g}", flush=True)

    coefficient = os.environ.get("GOGO_AMP_REWARD_COEF")
    if coefficient is not None and coefficient != "":
        if not hasattr(agent_cfg.algorithm, "amp_reward_coef"):
            raise ValueError("GOGO_AMP_REWARD_COEF is only valid for an AMP algorithm")
        agent_cfg.algorithm.amp_reward_coef = _parse_finite_float(
            "GOGO_AMP_REWARD_COEF", coefficient, minimum=0.0
        )
    task_reward_lerp = os.environ.get("GOGO_AMP_TASK_REWARD_LERP")
    if task_reward_lerp is not None and task_reward_lerp != "":
        if not hasattr(agent_cfg.algorithm, "amp_task_reward_lerp"):
            raise ValueError("GOGO_AMP_TASK_REWARD_LERP is only valid for an AMP algorithm")
        parsed_lerp = _parse_finite_float(
            "GOGO_AMP_TASK_REWARD_LERP", task_reward_lerp, minimum=0.0
        )
        if parsed_lerp > 1.0:
            raise ValueError("GOGO_AMP_TASK_REWARD_LERP must be <= 1.0")
        agent_cfg.algorithm.amp_task_reward_lerp = parsed_lerp
        if getattr(agent_cfg.algorithm, "amp_reward_mode", "lerp") == "lerp":
            print(
                "[INFO] AMP reward mix override: "
                f"task={parsed_lerp:.6g}, amp={1.0 - parsed_lerp:.6g}",
                flush=True,
            )
        else:
            print(f"[INFO] AMP lerp parameter is inactive in {agent_cfg.algorithm.amp_reward_mode} mode", flush=True)
    manifest = os.environ.get("GOGO_AMP_MANIFEST")
    if manifest:
        if not hasattr(agent_cfg.algorithm, "amp_manifest_path"):
            raise ValueError("GOGO_AMP_MANIFEST is only valid for an AMP algorithm")
        agent_cfg.algorithm.amp_manifest_path = str(Path(manifest).resolve())
        print(f"[INFO] AMP manifest override: {agent_cfg.algorithm.amp_manifest_path}", flush=True)
        print(
            f"[INFO] AMP reward coefficient override: {agent_cfg.algorithm.amp_reward_coef:.6g}",
            flush=True,
        )
    hidden_dims = os.environ.get("GOGO_AMP_DISCRIMINATOR_HIDDEN_DIMS")
    if hidden_dims:
        if not hasattr(agent_cfg.algorithm, "amp_discriminator_hidden_dims"):
            raise ValueError("GOGO_AMP_DISCRIMINATOR_HIDDEN_DIMS is only valid for an AMP algorithm")
        try:
            parsed_dims = [int(part.strip()) for part in hidden_dims.replace(":", ",").split(",") if part.strip()]
        except ValueError as exc:
            raise ValueError(
                "GOGO_AMP_DISCRIMINATOR_HIDDEN_DIMS must be comma-separated positive integers"
            ) from exc
        if not parsed_dims or any(width <= 0 for width in parsed_dims):
            raise ValueError("GOGO_AMP_DISCRIMINATOR_HIDDEN_DIMS must contain positive integers")
        agent_cfg.algorithm.amp_discriminator_hidden_dims = parsed_dims
        print(f"[INFO] AMP discriminator hidden dims override: {parsed_dims}", flush=True)
    instance_noise = os.environ.get("GOGO_AMP_INSTANCE_NOISE_STD")
    if instance_noise:
        if not hasattr(agent_cfg.algorithm, "amp_instance_noise_std"):
            raise ValueError("GOGO_AMP_INSTANCE_NOISE_STD is only valid for an AMP algorithm")
        agent_cfg.algorithm.amp_instance_noise_std = _parse_finite_float(
            "GOGO_AMP_INSTANCE_NOISE_STD", instance_noise, minimum=0.0
        )
        print(
            f"[INFO] AMP discriminator instance noise override: "
            f"{agent_cfg.algorithm.amp_instance_noise_std:.6g}",
            flush=True,
        )
    for env_name, config_name in (
        ("GOGO_AMP_BATCH_SIZE", "amp_batch_size"),
        ("GOGO_AMP_REPLAY_BUFFER_SIZE", "amp_replay_buffer_size"),
    ):
        value = os.environ.get(env_name)
        if value is None or value == "":
            continue
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ValueError(f"{env_name} must be a positive integer, got {value!r}") from exc
        if parsed <= 0 or not hasattr(agent_cfg.algorithm, config_name):
            raise ValueError(f"{env_name} must be a positive integer for an AMP algorithm")
        setattr(agent_cfg.algorithm, config_name, parsed)
        print(f"[INFO] AMP {config_name} override: {parsed}", flush=True)

    if not getattr(agent_cfg.algorithm, "amp_enabled", True):
        agent_cfg.algorithm.amp_task_reward_lerp = 1.0
        print("[INFO] AMP disabled: full task reward; discriminator/expert sampling/replay disabled", flush=True)


def _gogo_apply_terrain_and_command_overrides(env_cfg, agent_cfg=None) -> None:
    """Apply optional difficulty and command bounds before environment creation."""

    heading = os.environ.get('GOGO_HEADING_CONTROL')
    if heading is not None and heading.strip().lower() not in {'0', '1', 'false', 'true', 'off', 'on'}:
        raise ValueError('GOGO_HEADING_CONTROL must be 0/1, false/true, or off/on')
    slip_weight = os.environ.get('GOGO_CONTACT_SLIP_WEIGHT')
    if slip_weight is not None:
        parsed_slip_weight = _parse_finite_float('GOGO_CONTACT_SLIP_WEIGHT', slip_weight)
        if parsed_slip_weight >= 0.:
            raise ValueError('GOGO_CONTACT_SLIP_WEIGHT must be strictly negative')
        if not getattr(env_cfg, 'terrain_posture_enabled', False):
            raise ValueError('Contact-slip trial requires terrain posture recovery configuration')
        push = getattr(env_cfg.events, 'push_robot', None)
        if push is None or getattr(push.func, '__name__', '') != 'push_with_posture_grace':
            raise ValueError('Contact-slip trial requires posture push recovery grace')
        from isaaclab.managers import RewardTermCfg, SceneEntityCfg
        from gogo_learn.dreamwaq.contact_slip import contact_foot_slip

        feet = ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']
        env_cfg.rewards.pace_foot_slide = RewardTermCfg(
            func=contact_foot_slip, weight=parsed_slip_weight,
            params={
                'asset_cfg': SceneEntityCfg('robot', body_names=feet, preserve_order=True),
                'sensor_cfg': SceneEntityCfg('contact_forces', body_names=feet, preserve_order=True),
                'command_name': 'base_velocity', 'contact_threshold': 5.,
                'speed_deadband': .03, 'complex_scale': .25,
                'linear_threshold': .05, 'yaw_threshold': .1,
            },
        )
        print(f'[INFO] Contact-slip trial: weight={parsed_slip_weight:g}, sum over feet, '
              'current Fz>5N, speed deadband=0.03m/s, complex scale=0.25, posture recovery gate',
              flush=True)
    enabled = os.environ.get("GOGO_AMP_ENABLED")
    if enabled is not None:
        if enabled.strip().lower() not in {"0", "1", "false", "true", "off", "on"}:
            raise ValueError("GOGO_AMP_ENABLED must be 0/1, false/true, or off/on")
        env_cfg.amp_enabled = enabled.strip().lower() in {"1", "true", "on"}
    elif agent_cfg is not None and hasattr(agent_cfg.algorithm, "amp_enabled"):
        env_cfg.amp_enabled = bool(agent_cfg.algorithm.amp_enabled)
    if not getattr(env_cfg, "amp_enabled", True):
        env_cfg.amp_expert_state_initialization = False
        env_cfg.observations.amp_state = None

    difficulty_min = os.environ.get("GOGO_TERRAIN_DIFFICULTY_MIN")
    difficulty_max = os.environ.get("GOGO_TERRAIN_DIFFICULTY_MAX")
    if (difficulty_min is None) != (difficulty_max is None):
        raise ValueError(
            "GOGO_TERRAIN_DIFFICULTY_MIN and GOGO_TERRAIN_DIFFICULTY_MAX must be supplied together"
        )
    if difficulty_min is not None and difficulty_max is not None:
        low = _parse_finite_float("GOGO_TERRAIN_DIFFICULTY_MIN", difficulty_min, minimum=0.0)
        high = _parse_finite_float("GOGO_TERRAIN_DIFFICULTY_MAX", difficulty_max, minimum=0.0)
        if low > high or high > 1.0:
            raise ValueError(
                "terrain difficulty must satisfy 0 <= min <= max <= 1"
            )
        terrain = getattr(getattr(env_cfg.scene, "terrain", None), "terrain_generator", None)
        if terrain is None:
            raise ValueError("terrain difficulty override requires a terrain generator")
        terrain.difficulty_range = (low, high)
        print(f"[INFO] Terrain difficulty override: {low:.4f}..{high:.4f}", flush=True)

    for env_name, range_name, threshold_name in (
        ("GOGO_COMMAND_RANGE_X", "lin_vel_x", "min_abs_x"),
        ("GOGO_COMMAND_RANGE_Y", "lin_vel_y", "min_abs_y"),
        ("GOGO_COMMAND_RANGE_YAW", "ang_vel_z", "min_abs_yaw"),
        ("GOGO_COMMAND_RANGE_SIMPLE_X", "simple_terrain_lin_vel_x", "min_abs_x"),
    ):
        value = os.environ.get(env_name)
        if not value:
            continue
        parts = value.replace(":", ",").split(",")
        if len(parts) != 2:
            raise ValueError(f"{env_name} must contain two comma-separated floats")
        low, high = (_parse_finite_float(env_name, part.strip()) for part in parts)
        if not low <= 0.0 <= high:
            raise ValueError(f"{env_name} must satisfy min <= 0 <= max")
        command = env_cfg.commands.base_velocity
        min_abs = float(getattr(command, threshold_name, 0.0))
        if (low, high) != (0.0, 0.0) and max(-low, high) <= min_abs:
            raise ValueError(f"{env_name} cannot sample commands outside the {min_abs:g} dead zone")
        if range_name == "simple_terrain_lin_vel_x":
            setattr(command, range_name, (low, high))
        else:
            setattr(command.ranges, range_name, (low, high))
        print(f"[INFO] Training command range {range_name}: [{low:.6g}, {high:.6g}]", flush=True)

    if heading is not None:
        command = env_cfg.commands.base_velocity
        command.heading_command = heading.strip().lower() in {'1', 'true', 'on'}
        command.rel_heading_envs = 1.0 if command.heading_command else 0.0
        if command.heading_command:
            command.heading_control_stiffness = 0.5
            command.ranges.heading = (-math.pi, math.pi)
            command.resampling_time_range = (10.0, 10.0)
            curriculum = getattr(env_cfg.curriculum, 'command_velocity', None)
            if curriculum is not None:
                curriculum.params['max_range_yaw'] = command.ranges.ang_vel_z
                curriculum.params['restore_yaw_range'] = False
            print(f'[INFO] Go2 heading control: gain=0.5, heading=[-pi,pi], '
                  f'yaw_limits={command.ranges.ang_vel_z}, refresh=10s; '
                  'mixed category only, direct command families preserved; keep yaw limits on resume', flush=True)

    fixed_command = os.environ.get("GOGO_FIXED_COMMAND")
    if fixed_command:
        vx, vy, yaw = _parse_fixed_command(fixed_command)
        command = env_cfg.commands.base_velocity
        # CategoricalVelocityCommand enforces non-zero category ranges.  A
        # fixed-command diagnostic must use the standard uniform sampler so a
        # singleton range is valid and no stale min-abs/category constraints
        # can reject the run during the first reset.
        from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand

        command.class_type = UniformVelocityCommand
        command.ranges.lin_vel_x = (vx, vx)
        command.ranges.lin_vel_y = (vy, vy)
        command.ranges.ang_vel_z = (yaw, yaw)
        if hasattr(command.ranges, "heading"):
            command.ranges.heading = (0.0, 0.0)
        command.resampling_time_range = (1.0e9, 1.0e9)
        if hasattr(env_cfg.curriculum, "command_velocity"):
            env_cfg.curriculum.command_velocity = None
        if hasattr(command, "rel_standing_envs"):
            command.rel_standing_envs = 0.0
        if hasattr(command, "heading_command"):
            command.heading_command = False
        if hasattr(command, "rel_heading_envs"):
            command.rel_heading_envs = 0.0
        print(f"[INFO] Fixed training command override: vx={vx:.4f}, vy={vy:.4f}, yaw={yaw:.4f}", flush=True)


def _gogo_reset_amp_normalizer_if_requested(runner) -> None:
    if not getattr(getattr(runner, "alg", None), "amp_enabled", True):
        return
    if not _env_flag("GOGO_AMP_NORMALIZER_RESET", "0"):
        return
    reset = getattr(getattr(runner, "alg", None), "reset_amp_normalizer", None)
    if reset is None:
        raise ValueError("GOGO_AMP_NORMALIZER_RESET requires a DreamWaQ AMP runner")
    reset()
    print("[INFO] AMP normalizer reset to reference mean=0/std=1 initialization", flush=True)


def _gogo_reset_amp_optimizer_if_requested(runner) -> None:
    if not getattr(getattr(runner, "alg", None), "amp_enabled", True):
        return
    if not _env_flag("GOGO_AMP_OPTIMIZER_RESET", "0"):
        return
    reset = getattr(getattr(runner, "alg", None), "reset_amp_optimizer_state", None)
    if reset is None:
        raise ValueError("GOGO_AMP_OPTIMIZER_RESET requires a DreamWaQ AMP runner")
    reset()
    print("[INFO] AMP optimizer state reset; PPO/CENet optimizer state preserved", flush=True)


def _gogo_reset_amp_replay_if_requested(runner) -> None:
    if not getattr(getattr(runner, "alg", None), "amp_enabled", True):
        return
    if not _env_flag("GOGO_AMP_REPLAY_RESET", "0"):
        return
    reset = getattr(getattr(runner, "alg", None), "reset_amp_replay", None)
    if reset is None:
        raise ValueError("GOGO_AMP_REPLAY_RESET requires a DreamWaQ AMP runner")
    reset()
    print("[INFO] AMP replay buffer reset; starting with zero policy transitions", flush=True)


def _gogo_override_loaded_learning_rate(runner) -> None:
    """Reapply GOGO_LR after checkpoint optimizer state has been restored."""

    value = os.environ.get("GOGO_LR")
    if value is None or value == "":
        return
    learning_rate = _parse_finite_float("GOGO_LR", value, minimum=0.0)
    algorithm = getattr(runner, "alg", None)
    optimizer = getattr(algorithm, "optimizer", None)
    if optimizer is None:
        raise ValueError("GOGO_LR requires a runner with an optimizer")
    algorithm.learning_rate = learning_rate
    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] = learning_rate
    print(
        f"[INFO] Loaded optimizer state preserved; learning rate overridden to {learning_rate:.6g}",
        flush=True,
    )


def _is_gogo_a1_motor_task(task: str | None) -> bool:
    return str(task or "").startswith(("Gogo-A1-Flat", "Gogo-A1-PACE"))


def _is_manifest_pace_dreamwaq_task(task: str | None) -> bool:
    return str(task or "").startswith(("Gogo-A1-PACE-DreamWaQ-", "Gogo-A1-PACE-AMP-MLP-"))


def _verify_reference_rsl_runtime() -> None:
    """拒绝用 RSL-RL 5.x 误启动只支持 3.0.1 配置的训练链路。"""
    expected_root = os.environ.get("GOGO_RSL_RL_RUNTIME")
    if not expected_root:
        return
    import importlib.metadata as metadata
    import importlib.util

    try:
        version = metadata.version("rsl-rl-lib")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("找不到 RSL-RL；请通过 runtime_control.ps1 设置参考 3.0.1 runtime") from exc
    module_spec = importlib.util.find_spec("rsl_rl")
    module_origin = "" if module_spec is None or module_spec.origin is None else str(module_spec.origin)
    if version != "3.0.1" or str(Path(expected_root).resolve()).lower() not in module_origin.lower():
        raise RuntimeError(
            "DreamWaQ + AMP 需要参考 RSL-RL 3.0.1 runtime；"
            f"当前 version={version!r}, module={module_origin!r}, expected_root={expected_root!r}"
        )


def _gogo_get_joint_pos_action_term(env):
    action_manager = env.unwrapped.action_manager
    try:
        return action_manager.get_term("joint_pos")
    except Exception:
        active_terms = list(getattr(action_manager, "active_terms", []))
        if len(active_terms) != 1:
            raise RuntimeError(f"expected A1 joint_pos action term, got action terms {active_terms}")
        return action_manager.get_term(active_terms[0])


def _gogo_verify_a1_motor_runtime(env, task: str | None) -> None:
    if not _is_gogo_a1_motor_task(task):
        return

    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    actuator = robot.actuators.get("base_legs")
    actuator_name = actuator.__class__.__name__ if actuator is not None else "<missing>"
    is_pace = str(task or "").startswith("Gogo-A1-PACE")
    is_manifest_pace = _is_manifest_pace_dreamwaq_task(task)
    is_go2_zero_offset = str(task) in {
        "Gogo-A1-PACE-DreamWaQ-AMP-Go2-Zero-Offset-v0",
        "Gogo-A1-PACE-DreamWaQ-AMP-Go2-Zero-Offset-Play-v0",
        "Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-v0",
        "Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-Sampled-v0",
        "Gogo-A1-PACE-DreamWaQ-AMP-Privileged-Play-v0",
    }
    expected_pace_actuator = "PaceDCMotor" if is_manifest_pace else "PaceBiasedDCMotor"
    if str(task) == "Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Recovery-v0" or is_go2_zero_offset:
        expected_pace_actuator = "ReportedPaceDCMotor"
    if is_pace and actuator_name != expected_pace_actuator:
        raise RuntimeError(f"A1 PACE motor task must use {expected_pace_actuator} base_legs, got {actuator_name}")
    if actuator_name not in {"DCMotor", "PaceBiasedDCMotor", "PaceDCMotor", "ReportedPaceDCMotor"}:
        raise RuntimeError(f"A1 motor latency task must use a DCMotor-compatible base_legs actuator, got {actuator_name}")
    zero_offset_contract = getattr(unwrapped.cfg, "motor_zero_offset_contract", None)
    if is_go2_zero_offset or zero_offset_contract == "go2_startup_uniform_pm0035_v1":
        import json
        import torch

        bias = actuator.encoder_bias
        if actuator.cfg.encoder_bias != 0.0:
            raise RuntimeError("GO2 zero-offset trial must disable fitted PACE encoder bias")
        if not bool(bias.isfinite().all()) or bool((bias.abs() > 0.035).any()):
            raise RuntimeError("GO2 zero-offset runtime bias must remain within [-0.035, 0.035] rad")
        if str(task).endswith("-Play-v0") and bool((bias != 0.0).any()):
            raise RuntimeError("Nominal GO2 zero-offset play task must use zero encoder bias")
        if bias.ndim != 2 or bias.shape[1] != 12:
            raise RuntimeError(f"Motor zero-offset tensor must have shape (num_envs, 12), got {bias.shape}")
        stats = {
            "num_envs": int(bias.shape[0]), "num_joints": int(bias.shape[1]),
            "min": float(bias.min()), "max": float(bias.max()),
            "mean": float(bias.mean()), "std": float(bias.std(unbiased=False)),
            "per_joint_std_min": float(bias.std(dim=0, unbiased=False).min()),
            "different_first_two_envs": bool(bias.shape[0] > 1 and not torch.equal(bias[0], bias[1])),
        }
        unwrapped._gogo_motor_zero_offset_verification = stats
        print("[INFO] Motor zero-offset runtime verification: " + json.dumps(stats, sort_keys=True), flush=True)
        print(
            "[INFO] Verified GO2 motor zero-offset trial: fitted_bias=0, "
            f"runtime_range=[{float(bias.min()):.6f}, {float(bias.max()):.6f}] rad",
            flush=True,
        )

    if is_pace:
        from isaaclab_ext.a1_locomotion.pace_actuator_cfg import A1_PACE_JOINT_ORDER

        term = _gogo_get_joint_pos_action_term(env)
        action_joint_names = list(getattr(term, "_joint_names", []))
        if action_joint_names != list(A1_PACE_JOINT_ORDER):
            raise RuntimeError(
                "A1 PACE action joint order mismatch: "
                f"expected={list(A1_PACE_JOINT_ORDER)}, observed={action_joint_names}"
            )
        physics_dt = float(getattr(unwrapped, "physics_dt", getattr(unwrapped.cfg.sim, "dt", 0.005)))
        sim_dt_ms = physics_dt * 1000.0
        decimation = int(getattr(unwrapped.cfg, "decimation", 1))
        max_command_delay_ms = max(0.0, float(os.environ.get("GOGO_A1_MAX_COMMAND_DELAY_MS", "7.0")))
        max_command_delay_steps = min(max(0, int(round(max_command_delay_ms / sim_dt_ms))), max(0, decimation - 1))
        fitted_delay = "internal" if is_manifest_pace else f"{float(getattr(unwrapped.cfg, 'pace_delay_steps_continuous', float('nan'))):.3f} sim steps"
        print(
            "[INFO] Verified A1 PACE runtime: "
            f"actuator={actuator_name}, action_joint_order=PACE, "
            f"fitted_delay={fitted_delay}, "
            f"command_latency_randomization=0..{max_command_delay_steps} sim steps, "
            "encoder_bias_runtime_mode=actuator_pd",
            flush=True,
        )


def _gogo_configure_a1_sensor_noise_and_friction(env_cfg, task: str | None) -> None:
    """Apply per-run A1 observation noise and light contact-friction randomization."""
    if not _is_gogo_a1_motor_task(task):
        return
    if not _env_flag("GOGO_A1_SENSOR_NOISE_AND_FRICTION", "0"):
        return

    from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

    gravity_noise = max(0.0, _env_float("GOGO_A1_PROJECTED_GRAVITY_NOISE", 0.03))
    gyro_noise = max(0.0, _env_float("GOGO_A1_GYRO_NOISE", 0.10))
    joint_pos_noise = max(0.0, _env_float("GOGO_A1_JOINT_POS_NOISE", 0.006))
    joint_vel_noise = max(0.0, _env_float("GOGO_A1_JOINT_VEL_NOISE", 0.35))

    def _set_noise(group, term_name: str, half_range: float) -> None:
        term = getattr(group, term_name, None)
        if term is not None:
            term.noise = Unoise(n_min=-half_range, n_max=half_range)

    for group_name in ("policy", "critic"):
        group = getattr(env_cfg.observations, group_name, None)
        if group is None:
            continue
        group.enable_corruption = True
        _set_noise(group, "projected_gravity", gravity_noise)
        _set_noise(group, "base_ang_vel", gyro_noise)
        _set_noise(group, "joint_pos", joint_pos_noise)
        _set_noise(group, "joint_vel", joint_vel_noise)

    events = getattr(env_cfg, "events", None)
    physics_material = getattr(events, "physics_material", None) if events is not None else None
    static_friction = _env_float_pair("GOGO_A1_STATIC_FRICTION_RANGE", (0.75, 0.90))
    dynamic_friction = _env_float_pair("GOGO_A1_DYNAMIC_FRICTION_RANGE", (0.55, 0.70))
    restitution = _env_float_pair("GOGO_A1_RESTITUTION_RANGE", (0.0, 0.0))
    if physics_material is not None:
        physics_material.params["static_friction_range"] = static_friction
        physics_material.params["dynamic_friction_range"] = dynamic_friction
        physics_material.params["restitution_range"] = restitution
        physics_material.params["num_buckets"] = int(os.environ.get("GOGO_A1_FRICTION_BUCKETS", "64"))

    print(
        "[INFO] A1 sensor noise/friction randomization: "
        f"gravity=+/-{gravity_noise:.3f}, gyro=+/-{gyro_noise:.3f} rad/s, "
        f"joint_pos=+/-{joint_pos_noise:.4f} rad, joint_vel=+/-{joint_vel_noise:.3f} rad/s, "
        f"static_friction={static_friction[0]:.2f}..{static_friction[1]:.2f}, "
        f"dynamic_friction={dynamic_friction[0]:.2f}..{dynamic_friction[1]:.2f}",
        flush=True,
    )


def _gogo_install_a1_motor_latency_model(env) -> None:
    """Patch A1 joint-motor tasks with small physics-step command and sensor latency."""
    if not _env_flag("GOGO_A1_LATENCY_MODEL", "1"):
        print("[INFO] A1 motor latency model disabled by GOGO_A1_LATENCY_MODEL=0", flush=True)
        return

    import types

    import torch

    unwrapped = env.unwrapped
    obs_manager = unwrapped.observation_manager
    term = _gogo_get_joint_pos_action_term(env)

    if getattr(term, "_gogo_a1_latency_model_installed", False):
        return

    physics_dt = float(getattr(unwrapped, "physics_dt", getattr(unwrapped.cfg.sim, "dt", 0.005)))
    sim_dt_ms = physics_dt * 1000.0
    decimation = int(getattr(unwrapped.cfg, "decimation", 1))
    max_command_delay_ms = max(0.0, float(os.environ.get("GOGO_A1_MAX_COMMAND_DELAY_MS", "5.0")))
    max_sensor_delay_ms = max(0.0, float(os.environ.get("GOGO_A1_MAX_SENSOR_DELAY_MS", "5.0")))
    max_command_delay_steps = min(max(0, int(round(max_command_delay_ms / sim_dt_ms))), max(0, decimation - 1))
    max_sensor_delay_steps = max(0, int(round(max_sensor_delay_ms / sim_dt_ms)))

    original_process_actions = term.process_actions
    original_apply_actions = term.apply_actions
    original_reset = term.reset
    original_compute_group = obs_manager.compute_group
    original_scene_update = unwrapped.scene.update

    def _sample_lags(num_envs: int, max_delay: int, device) -> torch.Tensor:
        if max_delay <= 0:
            return torch.zeros(num_envs, dtype=torch.long, device=device)
        return torch.randint(0, max_delay + 1, (num_envs,), dtype=torch.long, device=device)

    def _ensure_command_state(self) -> None:
        target = self.processed_actions
        if getattr(self, "_gogo_a1_current_target", None) is not None and self._gogo_a1_current_target.shape == target.shape:
            return
        current_pos = self._asset.data.joint_pos[:, self._joint_ids]
        self._gogo_a1_previous_target = current_pos.clone()
        self._gogo_a1_current_target = current_pos.clone()
        self._gogo_a1_command_lag = _sample_lags(target.shape[0], max_command_delay_steps, target.device)
        self._gogo_a1_apply_substep = 0

    def _process_actions_with_latency(self, actions):
        _ensure_command_state(self)
        self._gogo_a1_previous_target[:] = self._gogo_a1_current_target
        original_process_actions(actions)
        self._gogo_a1_current_target[:] = self.processed_actions
        self._gogo_a1_apply_substep = 0
        self._gogo_a1_command_lag[:] = _sample_lags(
            self._gogo_a1_command_lag.shape[0], max_command_delay_steps, self._gogo_a1_command_lag.device
        )

    def _apply_actions_with_latency(self):
        if max_command_delay_steps <= 0:
            original_apply_actions()
            return
        _ensure_command_state(self)
        lag_mask = self._gogo_a1_command_lag > int(self._gogo_a1_apply_substep)
        target = torch.where(lag_mask.unsqueeze(1), self._gogo_a1_previous_target, self._gogo_a1_current_target)
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)
        self._gogo_a1_apply_substep += 1

    def _reset_action_latency(self, env_ids=None):
        original_reset(env_ids)
        if getattr(self, "_gogo_a1_current_target", None) is None:
            return
        ids = slice(None) if env_ids is None else env_ids
        current_pos = self._asset.data.joint_pos[:, self._joint_ids]
        self._gogo_a1_previous_target[ids] = current_pos[ids]
        self._gogo_a1_current_target[ids] = current_pos[ids]
        if max_command_delay_steps > 0:
            num_ids = current_pos.shape[0] if isinstance(ids, slice) else len(env_ids)
            self._gogo_a1_command_lag[ids] = _sample_lags(num_ids, max_command_delay_steps, current_pos.device)

    delayed_obs_terms = {"projected_gravity", "base_ang_vel", "joint_pos", "joint_vel"}

    def _ensure_obs_state() -> None:
        if hasattr(obs_manager, "_gogo_a1_obs_delay_buffers"):
            return
        obs_manager._gogo_a1_obs_delay_buffers = {}
        obs_manager._gogo_a1_obs_lags = {}

    def _source_obs(term_cfg):
        source = term_cfg.func(obs_manager._env, **term_cfg.params).clone()
        if term_cfg.modifiers is not None:
            for modifier in term_cfg.modifiers:
                source = modifier.func(source, **modifier.params)
        return source

    def _ensure_obs_term(group_name: str, term_name: str, source: torch.Tensor) -> None:
        _ensure_obs_state()
        obs_manager._gogo_a1_obs_delay_buffers.setdefault(group_name, {})
        obs_manager._gogo_a1_obs_lags.setdefault(group_name, {})
        term_buffers = obs_manager._gogo_a1_obs_delay_buffers[group_name]
        if term_name in term_buffers and term_buffers[term_name].shape[0] == source.shape[0]:
            return
        term_buffers[term_name] = source.unsqueeze(1).repeat(1, max_sensor_delay_steps + 1, 1).clone()
        obs_manager._gogo_a1_obs_lags[group_name][term_name] = _sample_lags(
            source.shape[0], max_sensor_delay_steps, source.device
        )

    def _capture_obs_latency_state() -> None:
        if max_sensor_delay_steps <= 0:
            return
        for group_name, term_names in obs_manager._group_obs_term_names.items():
            for term_name, term_cfg in zip(term_names, obs_manager._group_obs_term_cfgs[group_name]):
                if term_name not in delayed_obs_terms:
                    continue
                source = _source_obs(term_cfg)
                _ensure_obs_term(group_name, term_name, source)
                buffer = obs_manager._gogo_a1_obs_delay_buffers[group_name][term_name]
                buffer[:] = torch.roll(buffer, shifts=1, dims=1)
                buffer[:, 0, :] = source

    def _reset_obs_latency_state(group_name: str | None = None, env_ids=None) -> None:
        if max_sensor_delay_steps <= 0 or getattr(obs_manager, "_gogo_a1_obs_delay_buffers", None) is None:
            return
        groups = [group_name] if group_name else list(obs_manager._gogo_a1_obs_delay_buffers.keys())
        ids = slice(None) if env_ids is None else env_ids
        for group in groups:
            term_cfgs = dict(zip(obs_manager._group_obs_term_names[group], obs_manager._group_obs_term_cfgs[group]))
            for term_name, buffer in obs_manager._gogo_a1_obs_delay_buffers.get(group, {}).items():
                source = _source_obs(term_cfgs[term_name])
                buffer[ids] = source[ids].unsqueeze(1).repeat(1, max_sensor_delay_steps + 1, 1)
                if max_sensor_delay_steps > 0:
                    num_ids = source.shape[0] if isinstance(ids, slice) else len(env_ids)
                    obs_manager._gogo_a1_obs_lags[group][term_name][ids] = _sample_lags(
                        num_ids, max_sensor_delay_steps, source.device
                    )

    def _scene_update_with_obs_latency(scene_self, dt: float) -> None:
        original_scene_update(dt)
        _capture_obs_latency_state()

    def _compute_group_with_obs_latency(self, group_name: str, update_history: bool = False):
        if max_sensor_delay_steps <= 0 or group_name not in self._group_obs_term_names:
            return original_compute_group(group_name, update_history=update_history)

        group_term_names = self._group_obs_term_names[group_name]
        group_obs = dict.fromkeys(group_term_names, None)
        obs_terms = zip(group_term_names, self._group_obs_term_cfgs[group_name])

        for term_name, term_cfg in obs_terms:
            obs = _source_obs(term_cfg)

            if term_name in delayed_obs_terms:
                _ensure_obs_term(group_name, term_name, obs)
                env_ids = torch.arange(obs.shape[0], device=obs.device)
                obs = self._gogo_a1_obs_delay_buffers[group_name][term_name][
                    env_ids, self._gogo_a1_obs_lags[group_name][term_name], :
                ]

            if isinstance(term_cfg.noise, torch.nn.Module):
                obs = term_cfg.noise(obs)
            else:
                from isaaclab.utils import noise

                if isinstance(term_cfg.noise, noise.NoiseCfg):
                    obs = term_cfg.noise.func(obs, term_cfg.noise)
                elif isinstance(term_cfg.noise, noise.NoiseModelCfg) and term_cfg.noise.func is not None:
                    obs = term_cfg.noise.func(obs)
            if term_cfg.clip:
                obs = obs.clip_(min=term_cfg.clip[0], max=term_cfg.clip[1])
            if term_cfg.scale is not None:
                obs = obs.mul_(term_cfg.scale)
            if term_cfg.history_length > 0:
                circular_buffer = self._group_obs_term_history_buffer[group_name][term_name]
                if update_history:
                    circular_buffer.append(obs)
                elif circular_buffer._buffer is None:
                    from isaaclab.utils.buffers import CircularBuffer

                    circular_buffer = CircularBuffer(
                        max_len=circular_buffer.max_length,
                        batch_size=circular_buffer.batch_size,
                        device=circular_buffer.device,
                    )
                    circular_buffer.append(obs)

                if term_cfg.flatten_history_dim:
                    group_obs[term_name] = circular_buffer.buffer.reshape(self._env.num_envs, -1)
                else:
                    group_obs[term_name] = circular_buffer.buffer
            else:
                group_obs[term_name] = obs

        if self._group_obs_concatenate[group_name]:
            return torch.cat(list(group_obs.values()), dim=self._group_obs_concatenate_dim[group_name])
        return group_obs

    original_env_reset_idx = unwrapped._reset_idx

    def _reset_idx_with_latency(env_self, env_ids):
        result = original_env_reset_idx(env_ids)
        _reset_obs_latency_state(env_ids=env_ids)
        return result

    term.process_actions = types.MethodType(_process_actions_with_latency, term)
    term.apply_actions = types.MethodType(_apply_actions_with_latency, term)
    term.reset = types.MethodType(_reset_action_latency, term)
    term._gogo_a1_latency_model_installed = True
    obs_manager.compute_group = types.MethodType(_compute_group_with_obs_latency, obs_manager)
    unwrapped.scene.update = types.MethodType(_scene_update_with_obs_latency, unwrapped.scene)
    unwrapped._reset_idx = types.MethodType(_reset_idx_with_latency, unwrapped)
    print(
        "[INFO] Installed A1 motor latency model: "
        f"command_delay=0..{max_command_delay_steps} sim steps (~0..{max_command_delay_steps * sim_dt_ms:.1f} ms), "
        f"sensor_delay=0..{max_sensor_delay_steps} sim steps (~0..{max_sensor_delay_steps * sim_dt_ms:.1f} ms)",
        flush=True,
    )


def _gogo_install_dog_servo_dc_action_model(env) -> None:
    """Patch dog joint-position targets to mimic light DC/servo non-idealities during training."""
    if not _env_flag("GOGO_DOG_DC_ACTION_MODEL", "1"):
        print("[INFO] Dog servo DC target model disabled by GOGO_DOG_DC_ACTION_MODEL=0", flush=True)
        return

    import types

    import torch

    unwrapped = env.unwrapped
    action_manager = unwrapped.action_manager
    try:
        term = action_manager.get_term("joint_pos")
    except Exception:
        active_terms = list(getattr(action_manager, "active_terms", []))
        if len(active_terms) != 1:
            raise RuntimeError(f"expected dog servo joint_pos action term, got action terms {active_terms}")
        term = action_manager.get_term(active_terms[0])

    if getattr(term, "_gogo_dc_action_model_installed", False):
        return

    max_delay = max(0, int(os.environ.get("GOGO_DOG_DC_MAX_DELAY", "1")))
    deadband = max(0.0, float(os.environ.get("GOGO_DOG_DC_DEADBAND", "0.004")))
    max_target_step = max(1.0e-6, float(os.environ.get("GOGO_DOG_DC_MAX_TARGET_STEP", "0.055")))
    no_load_speed = max(1.0e-6, float(os.environ.get("GOGO_DOG_DC_NO_LOAD_SPEED", "7.0")))
    min_speed_scale = min(1.0, max(0.05, float(os.environ.get("GOGO_DOG_DC_MIN_SPEED_SCALE", "0.45"))))
    voltage_range = _env_float_pair("GOGO_DOG_DC_VOLTAGE_SCALE_RANGE", (0.92, 1.00))
    voltage_low, voltage_high = min(voltage_range), max(voltage_range)

    original_reset = term.reset

    def _ensure_state(self):
        target = self.processed_actions
        if getattr(self, "_gogo_dc_target", None) is not None and self._gogo_dc_target.shape == target.shape:
            return
        current_pos = self._asset.data.joint_pos[:, self._joint_ids]
        self._gogo_dc_target = current_pos.clone()
        self._gogo_dc_delay_buffer = target.unsqueeze(1).repeat(1, max_delay + 1, 1).clone()
        if max_delay > 0:
            self._gogo_dc_lag = torch.randint(
                0,
                max_delay + 1,
                (target.shape[0],),
                dtype=torch.long,
                device=target.device,
            )
        else:
            self._gogo_dc_lag = torch.zeros(target.shape[0], dtype=torch.long, device=target.device)
        self._gogo_dc_voltage = voltage_low + (voltage_high - voltage_low) * torch.rand(
            target.shape[0],
            device=target.device,
        )

    def _reset_state(self, env_ids=None):
        original_reset(env_ids)
        if getattr(self, "_gogo_dc_target", None) is None:
            return
        ids = slice(None) if env_ids is None else env_ids
        current_pos = self._asset.data.joint_pos[:, self._joint_ids]
        self._gogo_dc_target[ids] = current_pos[ids]
        self._gogo_dc_delay_buffer[ids] = current_pos[ids].unsqueeze(1).repeat(1, max_delay + 1, 1)
        if max_delay > 0:
            num_ids = current_pos.shape[0] if isinstance(ids, slice) else len(env_ids)
            self._gogo_dc_lag[ids] = torch.randint(
                0,
                max_delay + 1,
                (num_ids,),
                dtype=torch.long,
                device=current_pos.device,
            )
        self._gogo_dc_voltage[ids] = voltage_low + (voltage_high - voltage_low) * torch.rand(
            current_pos[ids].shape[0],
            device=current_pos.device,
        )

    def _apply_actions_with_dc_target_model(self):
        _ensure_state(self)
        target = self.processed_actions
        if max_delay > 0:
            self._gogo_dc_delay_buffer = torch.roll(self._gogo_dc_delay_buffer, shifts=1, dims=1)
            self._gogo_dc_delay_buffer[:, 0, :] = target
            env_ids = torch.arange(target.shape[0], device=target.device)
            delayed_target = self._gogo_dc_delay_buffer[env_ids, self._gogo_dc_lag, :]
        else:
            delayed_target = target

        current_vel = self._asset.data.joint_vel[:, self._joint_ids]
        speed_scale = torch.clamp(1.0 - torch.abs(current_vel) / no_load_speed, min=min_speed_scale, max=1.0)
        allowed_step = max_target_step * speed_scale * self._gogo_dc_voltage.unsqueeze(1)
        target_delta = delayed_target - self._gogo_dc_target
        if deadband > 0.0:
            target_delta = torch.where(torch.abs(target_delta) < deadband, torch.zeros_like(target_delta), target_delta)
        self._gogo_dc_target = self._gogo_dc_target + torch.clamp(target_delta, -allowed_step, allowed_step)
        self._asset.set_joint_position_target(self._gogo_dc_target, joint_ids=self._joint_ids)

    term.reset = types.MethodType(_reset_state, term)
    term.apply_actions = types.MethodType(_apply_actions_with_dc_target_model, term)
    term._gogo_dc_action_model_installed = True
    print(
        "[INFO] Installed dog servo PD target DC model: "
        f"delay=0..{max_delay} steps, deadband={deadband:.4f} rad, "
        f"max_step={max_target_step:.4f} rad/apply, no_load_speed={no_load_speed:.2f} rad/s, "
        f"min_speed_scale={min_speed_scale:.2f}, voltage_scale={voltage_low:.2f}..{voltage_high:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    _verify_reference_rsl_runtime()
    source = TRAIN_SCRIPT.read_text(encoding="utf-8")
    source = source.replace(
        "# PLACEHOLDER: Extension template (do not remove this comment)",
        "import isaaclab_ext.a1_locomotion  # noqa: F401\n"
        "import isaaclab_ext.gogo2_locomotion  # noqa: F401\n"
        "# PLACEHOLDER: Extension template (do not remove this comment)",
        1,
    )
    source = source.replace(
        "    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)\n",
        "    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)\n"
        "    experiment_name_override = os.environ.get(\"GOGO_EXPERIMENT_NAME\")\n"
        "    if experiment_name_override:\n"
        "        agent_cfg.experiment_name = experiment_name_override\n"
        "    run_name_override = os.environ.get(\"GOGO_RUN_NAME\")\n"
        "    if run_name_override:\n"
        "        agent_cfg.run_name = run_name_override\n"
        "    _gogo_apply_amp_diagnostic_overrides(agent_cfg)\n",
        1,
    )
    source = source.replace(
        "    if agent_cfg.class_name == \"OnPolicyRunner\":\n"
        "        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)\n"
        "    elif agent_cfg.class_name == \"DistillationRunner\":\n",
        "    if agent_cfg.class_name == \"OnPolicyRunner\":\n"
        "        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)\n"
        "    elif agent_cfg.class_name == \"DreamWaQOnPolicyRunner\":\n"
        "        import rsl_rl.runners.on_policy_runner as _gogo_runner_module\n"
        "        runner = _gogo_runner_module.DreamWaQOnPolicyRunner(\n"
        "            env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device\n"
        "        )\n"
        "    elif agent_cfg.class_name == \"DreamWaQAMPOnPolicyRunner\":\n"
        "        import rsl_rl.runners.on_policy_runner as _gogo_runner_module\n"
        "        runner = _gogo_runner_module.DreamWaQAMPOnPolicyRunner(\n"
        "            env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device\n"
        "        )\n"
        "    elif agent_cfg.class_name == \"AMPMLPOnPolicyRunner\":\n"
        "        import rsl_rl.runners.on_policy_runner as _gogo_runner_module\n"
        "        runner = _gogo_runner_module.AMPMLPOnPolicyRunner(\n"
        "            env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device\n"
        "        )\n"
        "    elif agent_cfg.class_name == \"DistillationRunner\":\n",
        1,
    )
    source = source.replace(
        "    agent_cfg.max_iterations = (\n"
        "        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations\n"
        "    )\n",
        "    agent_cfg.max_iterations = (\n"
        "        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations\n"
        "    )\n"
        "    num_steps_override = os.environ.get(\"GOGO_NUM_STEPS_PER_ENV\")\n"
        "    if num_steps_override:\n"
        "        agent_cfg.num_steps_per_env = int(num_steps_override)\n"
        "    epochs_override = os.environ.get(\"GOGO_NUM_LEARNING_EPOCHS\")\n"
        "    if epochs_override:\n"
        "        agent_cfg.algorithm.num_learning_epochs = int(epochs_override)\n"
        "    mini_batches_override = os.environ.get(\"GOGO_NUM_MINI_BATCHES\")\n"
        "    if mini_batches_override:\n"
        "        agent_cfg.algorithm.num_mini_batches = int(mini_batches_override)\n"
        "    if any((num_steps_override, epochs_override, mini_batches_override)):\n"
        "        print(\"[INFO] Runtime speed overrides: \"\n"
        "              f\"steps/env={agent_cfg.num_steps_per_env}, \"\n"
        "              f\"epochs={agent_cfg.algorithm.num_learning_epochs}, \"\n"
        "              f\"mini_batches={agent_cfg.algorithm.num_mini_batches}\", flush=True)\n"
        "    lr_override = os.environ.get(\"GOGO_LR\")\n"
        "    if lr_override:\n"
        "        agent_cfg.algorithm.learning_rate = float(lr_override)\n"
        "    entropy_override = os.environ.get(\"GOGO_ENTROPY_COEF\")\n"
        "    if entropy_override:\n"
        "        agent_cfg.algorithm.entropy_coef = float(entropy_override)\n"
        "    desired_kl_override = os.environ.get(\"GOGO_DESIRED_KL\")\n"
        "    if desired_kl_override:\n"
        "        agent_cfg.algorithm.desired_kl = float(desired_kl_override)\n"
        "    schedule_override = os.environ.get(\"GOGO_SCHEDULE\")\n"
        "    if schedule_override:\n"
        "        agent_cfg.algorithm.schedule = schedule_override\n"
        "    cenet_estimation_override = os.environ.get(\"GOGO_CENET_ESTIMATION_COEF\")\n"
        "    if cenet_estimation_override and hasattr(agent_cfg.algorithm, \"cenet_estimation_coef\"):\n"
        "        agent_cfg.algorithm.cenet_estimation_coef = float(cenet_estimation_override)\n"
        "    cenet_reconstruction_override = os.environ.get(\"GOGO_CENET_RECONSTRUCTION_COEF\")\n"
        "    if cenet_reconstruction_override and hasattr(agent_cfg.algorithm, \"cenet_reconstruction_coef\"):\n"
        "        agent_cfg.algorithm.cenet_reconstruction_coef = float(cenet_reconstruction_override)\n"
        "    cenet_kl_override = os.environ.get(\"GOGO_CENET_KL_BETA\")\n"
        "    if cenet_kl_override and hasattr(agent_cfg.algorithm, \"cenet_kl_beta\"):\n"
        "        agent_cfg.algorithm.cenet_kl_beta = float(cenet_kl_override)\n"
        "    cenet_reconstruction_target_override = os.environ.get(\"GOGO_CENET_RECONSTRUCTION_TARGET\")\n"
        "    if cenet_reconstruction_target_override and hasattr(agent_cfg.algorithm, \"cenet_reconstruction_target\"):\n"
        "        agent_cfg.algorithm.cenet_reconstruction_target = cenet_reconstruction_target_override\n"
        "    adaboot_override = os.environ.get(\"GOGO_ADABOOT\")\n"
        "    if adaboot_override is not None and hasattr(agent_cfg.algorithm, \"adaboot\"):\n"
        "        agent_cfg.algorithm.adaboot = adaboot_override not in {\"0\", \"false\", \"False\", \"no\", \"No\"}\n"
        "    save_interval_override = os.environ.get(\"GOGO_SAVE_INTERVAL\")\n"
        "    if save_interval_override:\n"
        "        agent_cfg.save_interval = int(save_interval_override)\n",
        1,
    )
    source = source.replace(
        "    # set the environment seed\n",
        "    _gogo_configure_a1_sensor_noise_and_friction(env_cfg, args_cli.task)\n"
        "    _gogo_apply_terrain_and_command_overrides(env_cfg, agent_cfg)\n"
        "    # set the environment seed\n",
        1,
    )
    source = source.replace(
        "    if agent_cfg.resume or agent_cfg.algorithm.class_name == \"Distillation\":\n"
        "        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)\n",
        "    if agent_cfg.resume or agent_cfg.algorithm.class_name == \"Distillation\" or os.environ.get(\"GOGO_RESUME_PATH\"):\n"
        "        abs_checkpoint = os.environ.get(\"GOGO_RESUME_PATH\")\n"
        "        if not abs_checkpoint and agent_cfg.load_checkpoint and os.path.isabs(str(agent_cfg.load_checkpoint)):\n"
        "            abs_checkpoint = str(agent_cfg.load_checkpoint)\n"
        "        if abs_checkpoint:\n"
        "            resume_path = abs_checkpoint\n"
        "        else:\n"
        "            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)\n",
        1,
    )
    source = source.replace(
        "    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=\"rgb_array\" if args_cli.video else None)\n",
        "    if os.environ.get(\"GOGO_RESUME_PATH\") and \"DreamWaQ\" in agent_cfg.class_name:\n"
        "        _gogo_restore_migrated_checkpoint_contract(env_cfg, agent_cfg, os.environ[\"GOGO_RESUME_PATH\"])\n"
        "    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=\"rgb_array\" if args_cli.video else None)\n"
        "    if _is_gogo_a1_motor_task(args_cli.task):\n"
        "        if _is_manifest_pace_dreamwaq_task(args_cli.task):\n"
        "            os.environ[\"GOGO_A1_LATENCY_MODEL\"] = \"0\"\n"
        "        elif str(args_cli.task or \"\").startswith(\"Gogo-A1-PACE\"):\n"
        "            os.environ.setdefault(\"GOGO_A1_MAX_COMMAND_DELAY_MS\", os.environ.get(\"A1_PACE_COMMAND_DELAY_MS\", \"7.0\"))\n"
        "            os.environ.setdefault(\"GOGO_A1_MAX_SENSOR_DELAY_MS\", os.environ.get(\"A1_PACE_SENSOR_DELAY_MS\", \"0.0\"))\n"
        "        _gogo_verify_a1_motor_runtime(env, args_cli.task)\n"
        "        _gogo_install_a1_motor_latency_model(env)\n"
        "    if str(args_cli.task or \"\").startswith(\"Gogo-Dog-Servo\"):\n"
        "        robot_cfg = env_cfg.scene.robot\n"
        "        asset_path = str(getattr(robot_cfg.spawn, \"asset_path\", \"\"))\n"
        "        if not asset_path.endswith(\"assets/dog/dog.xml\"):\n"
        "            raise RuntimeError(f\"dog servo task must use assets/dog/dog.xml, got {asset_path}\")\n"
        "        spawn_cfg = robot_cfg.spawn\n"
        "        if getattr(spawn_cfg, \"self_collision\", None) is not False:\n"
        "            raise RuntimeError(\"dog servo task must import with self_collision=False\")\n"
        "        articulation_props = getattr(spawn_cfg, \"articulation_props\", None)\n"
        "        if getattr(articulation_props, \"enabled_self_collisions\", None) is not False:\n"
        "            raise RuntimeError(\"dog servo task must set enabled_self_collisions=False\")\n"
        "        if tuple(robot_cfg.init_state.pos) != (0.0, 0.0, 0.138):\n"
        "            raise RuntimeError(f\"dog servo task must start at pos z=0.138, got {robot_cfg.init_state.pos}\")\n"
        "        robot = env.unwrapped.scene[\"robot\"]\n"
        "        actuator = robot.actuators.get(\"servos\")\n"
        "        actuator_name = actuator.__class__.__name__ if actuator is not None else \"<missing>\"\n"
        "        if actuator_name != \"ImplicitActuator\":\n"
        "            raise RuntimeError(f\"dog servo task must use ImplicitActuator, got {actuator_name}\")\n"
        "        _gogo_install_dog_servo_dc_action_model(env)\n"
        "        print(\"[INFO] Verified dog servo runtime model: assets/dog/dog.xml + ImplicitActuator PD\", flush=True)\n",
        1,
    )
    source = source.replace(
        "    if agent_cfg.resume or agent_cfg.algorithm.class_name == \"Distillation\":\n"
        "        print(f\"[INFO]: Loading model checkpoint from: {resume_path}\")\n",
        "    if agent_cfg.resume or agent_cfg.algorithm.class_name == \"Distillation\" or os.environ.get(\"GOGO_RESUME_PATH\"):\n"
        "        print(f\"[INFO]: Loading model checkpoint from: {resume_path}\")\n",
        1,
    )
    source = source.replace(
        "        runner.load(resume_path)\n",
        "        runner.load(resume_path, load_optimizer=os.environ.get(\"GOGO_LOAD_OPTIMIZER\", \"1\") != \"0\")\n"
        "        _gogo_override_loaded_learning_rate(runner)\n"
        "        _gogo_reset_amp_normalizer_if_requested(runner)\n"
        "        _gogo_reset_amp_optimizer_if_requested(runner)\n"
        "        _gogo_reset_amp_replay_if_requested(runner)\n"
        "        action_std_set = os.environ.get(\"GOGO_ACTION_STD_SET\")\n"
        "        if action_std_set:\n"
        "            std_value = float(action_std_set)\n"
        "            policy = runner.alg.policy\n"
        "            if hasattr(policy, \"std\"):\n"
        "                policy.std.data.fill_(std_value)\n"
        "            elif hasattr(policy, \"log_std\"):\n"
        "                policy.log_std.data.fill_(__import__(\"math\").log(std_value))\n"
        "        action_std_max = os.environ.get(\"GOGO_ACTION_STD_MAX\")\n"
        "        if action_std_max:\n"
        "            max_std = float(action_std_max)\n"
        "            policy = runner.alg.policy\n"
        "            if hasattr(policy, \"std\"):\n"
        "                policy.std.data.clamp_(max=max_std)\n"
        "            elif hasattr(policy, \"log_std\"):\n"
        "                policy.log_std.data.clamp_(max=__import__(\"math\").log(max_std))\n",
        1,
    )
    source = source.replace(
        "    # dump the configuration into log-directory\n",
        "    if not (agent_cfg.resume or agent_cfg.algorithm.class_name == \"Distillation\" or os.environ.get(\"GOGO_RESUME_PATH\")):\n"
        "        _gogo_reset_amp_normalizer_if_requested(runner)\n"
        "    # dump the configuration into log-directory\n",
        1,
    )
    if "GOGO2_SUPERVISED_REFERENCE" in os.environ:
        device_anchor = "    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device\n"
        if source.count(device_anchor) != 1:
            raise RuntimeError("Isaac Lab training entry changed before GoGoBot device setup")
        source = source.replace(device_anchor, device_anchor + "    agent_cfg.device = env_cfg.sim.device\n", 1)
        anchor = "    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)\n"
        if source.count(anchor) != 1:
            raise RuntimeError("Isaac Lab training entry changed before the GoGoBot pretraining hook")
        source = source.replace(
            anchor,
            "    from gogo_learn.gogo2.supervised_dreamwaq import SUPERVISED_TASKS, pretrain_dreamwaq\n"
            "    if args_cli.task not in SUPERVISED_TASKS or agent_cfg.resume or os.environ.get('GOGO_RESUME_PATH'):\n"
            "        raise ValueError('GoGoBot pretraining requires a fresh supervised task')\n"
            "    pretrain_dreamwaq(runner, os.environ['GOGO2_SUPERVISED_REFERENCE'],\n"
            "                      int(os.environ['GOGO2_SUPERVISED_STEPS']),\n"
            "                      int(os.environ['GOGO2_SUPERVISED_EPOCHS']))\n"
            + anchor,
            1,
        )
    globals_dict = {
        "__name__": "__main__",
        "__file__": str(TRAIN_SCRIPT),
        "__package__": None,
        "_gogo_configure_a1_sensor_noise_and_friction": _gogo_configure_a1_sensor_noise_and_friction,
        "_is_gogo_a1_motor_task": _is_gogo_a1_motor_task,
        "_is_manifest_pace_dreamwaq_task": _is_manifest_pace_dreamwaq_task,
        "_gogo_verify_a1_motor_runtime": _gogo_verify_a1_motor_runtime,
        "_gogo_install_a1_motor_latency_model": _gogo_install_a1_motor_latency_model,
        "_gogo_reset_amp_optimizer_if_requested": _gogo_reset_amp_optimizer_if_requested,
        "_gogo_reset_amp_replay_if_requested": _gogo_reset_amp_replay_if_requested,
        "_gogo_override_loaded_learning_rate": _gogo_override_loaded_learning_rate,
        "_gogo_install_dog_servo_dc_action_model": _gogo_install_dog_servo_dc_action_model,
        "_gogo_apply_amp_diagnostic_overrides": _gogo_apply_amp_diagnostic_overrides,
        "_gogo_apply_terrain_and_command_overrides": _gogo_apply_terrain_and_command_overrides,
        "_gogo_reset_amp_normalizer_if_requested": _gogo_reset_amp_normalizer_if_requested,
        "_gogo_restore_migrated_checkpoint_contract": _gogo_restore_migrated_checkpoint_contract,
    }
    exec(compile(source, str(TRAIN_SCRIPT), "exec"), globals_dict)
