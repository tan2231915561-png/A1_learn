from __future__ import annotations

import math
from pathlib import Path
import types

import torch
from isaaclab.managers import SceneEntityCfg
import isaaclab.utils.math as math_utils


def trot_phase_offsets_for_foot_order(foot_names: tuple[str, ...] | list[str]) -> tuple[float, ...]:
    """Return diagonal-trot phase offsets for an explicit FL/FR/RL/RR foot order."""
    legs = tuple(name.upper().removesuffix("_FOOT") for name in foot_names)
    expected = {"FL", "FR", "RL", "RR"}
    if len(legs) != 4 or set(legs) != expected:
        raise ValueError(f"foot_names must contain FL/FR/RL/RR exactly once, got {foot_names!r}")
    return tuple(0.0 if leg in {"FL", "RR"} else 0.5 for leg in legs)


TROT_FOOT_PHASE_ORDER = ("FL_foot", "RR_foot", "FR_foot", "RL_foot")
TROT_FOOT_PHASE_OFFSETS = trot_phase_offsets_for_foot_order(TROT_FOOT_PHASE_ORDER)
TROT_F_MIN = 1.4
TROT_F_MAX = 3.2
TROT_F_GAIN = 0.8
TROT_GATE_SHARPNESS = 10.0


def random_short_body_impact(
    env,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="trunk"),
    force_magnitude_range: tuple[float, float] = (35.0, 140.0),
    torque_magnitude_range: tuple[float, float] = (0.0, 12.0),
    duration_range_s: tuple[float, float] = (0.08, 0.18),
    vertical_force_fraction_range: tuple[float, float] = (-0.12, 0.18),
    start_after_s: float = 20.0,
    ramp_duration_s: float = 600.0,
    ramp_start_scale: float = 0.25,
) -> None:
    """Apply a short randomized body wrench, approximating a kick from any side."""

    asset = env.scene[asset_cfg.name]
    _install_external_wrench_hooks(env, asset)
    _clear_expired_external_wrenches(env)

    elapsed_s = float(env.common_step_counter) * float(env.step_dt)
    if elapsed_s < start_after_s:
        return

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=asset.device)
    else:
        env_ids = env_ids.to(device=asset.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return

    if ramp_duration_s <= 0.0:
        ramp = 1.0
    else:
        ramp = min(max((elapsed_s - start_after_s) / ramp_duration_s, 0.0), 1.0)
        ramp = ramp_start_scale + (1.0 - ramp_start_scale) * ramp

    body_ids = asset_cfg.body_ids if asset_cfg.body_ids is not None else [0]
    num_envs = int(env_ids.numel())
    num_bodies = len(body_ids)
    force_mag = _sample_uniform_tuple(force_magnitude_range, (num_envs, 1), asset.device) * ramp
    theta = 2.0 * math.pi * torch.rand((num_envs, 1), device=asset.device)
    vertical_fraction = _sample_uniform_tuple(vertical_force_fraction_range, (num_envs, 1), asset.device)
    force_dir = torch.cat((torch.cos(theta), torch.sin(theta), vertical_fraction), dim=1)
    force_dir = force_dir / torch.clamp(torch.linalg.norm(force_dir, dim=1, keepdim=True), min=1.0e-6)
    forces = (force_mag * force_dir).unsqueeze(1).repeat(1, num_bodies, 1)

    torque_mag = _sample_uniform_tuple(torque_magnitude_range, (num_envs, 1), asset.device) * ramp
    torque_dir = torch.randn((num_envs, 3), device=asset.device)
    torque_dir = torque_dir / torch.clamp(torch.linalg.norm(torque_dir, dim=1, keepdim=True), min=1.0e-6)
    torques = (torque_mag * torque_dir).unsqueeze(1).repeat(1, num_bodies, 1)

    durations = _sample_uniform_tuple(duration_range_s, (num_envs,), asset.device)
    channel = _set_external_wrench_channel(
        env=env,
        channel_name="body_impact",
        env_ids=env_ids,
        body_ids=body_ids,
        forces=forces,
        torques=torques,
        active_until_s=elapsed_s + durations,
    )

    if not channel["reported"]:
        print(
            "[INFO] A1 short body impact event active: "
            f"force={force_magnitude_range} N, torque={torque_magnitude_range} Nm, "
            f"duration={duration_range_s} s, ramp_start={start_after_s:.1f}s/{ramp_duration_s:.1f}s",
            flush=True,
        )
        channel["reported"] = True


def random_foot_resistance(
    env,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("FL_foot", "FR_foot", "RL_foot", "RR_foot")),
    force_magnitude_range: tuple[float, float] = (8.0, 36.0),
    downward_force_range: tuple[float, float] = (0.0, 10.0),
    duration_range_s: tuple[float, float] = (0.06, 0.16),
    start_after_s: float = 20.0,
    ramp_duration_s: float = 600.0,
    ramp_start_scale: float = 0.20,
    min_foot_speed_mps: float = 0.05,
    moving_foot_bias: float = 0.05,
) -> None:
    """Apply short resistance to a randomly selected moving foot, approximating a trip."""

    asset = env.scene[asset_cfg.name]
    _install_external_wrench_hooks(env, asset)
    _clear_expired_external_wrenches(env)

    elapsed_s = float(env.common_step_counter) * float(env.step_dt)
    if elapsed_s < start_after_s:
        return

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=asset.device)
    else:
        env_ids = env_ids.to(device=asset.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return

    body_ids = asset_cfg.body_ids if asset_cfg.body_ids is not None else []
    if len(body_ids) == 0:
        raise RuntimeError("random_foot_resistance requires resolved foot body ids")
    body_ids_tensor = torch.as_tensor(body_ids, dtype=torch.long, device=asset.device)

    if ramp_duration_s <= 0.0:
        ramp = 1.0
    else:
        ramp = min(max((elapsed_s - start_after_s) / ramp_duration_s, 0.0), 1.0)
        ramp = ramp_start_scale + (1.0 - ramp_start_scale) * ramp

    num_envs = int(env_ids.numel())
    num_feet = int(body_ids_tensor.numel())
    foot_vel_w = asset.data.body_lin_vel_w[env_ids][:, body_ids_tensor, :]
    foot_speed_xy = torch.linalg.norm(foot_vel_w[..., :2], dim=-1)
    sample_weights = torch.clamp(foot_speed_xy + float(moving_foot_bias), min=1.0e-4)
    selected_local_foot = torch.multinomial(sample_weights, num_samples=1).squeeze(1)

    row_ids = torch.arange(num_envs, dtype=torch.long, device=asset.device)
    selected_vel_xy = foot_vel_w[row_ids, selected_local_foot, :2]
    selected_speed = torch.linalg.norm(selected_vel_xy, dim=-1, keepdim=True)
    foot_resist_dir_xy = -selected_vel_xy / torch.clamp(selected_speed, min=1.0e-6)

    root_vel_xy = asset.data.root_lin_vel_w[env_ids, :2]
    root_speed = torch.linalg.norm(root_vel_xy, dim=-1, keepdim=True)
    fallback_dir_xy = -root_vel_xy / torch.clamp(root_speed, min=1.0e-6)
    default_dir_xy = torch.zeros_like(fallback_dir_xy)
    default_dir_xy[:, 0] = -1.0
    fallback_dir_xy = torch.where(root_speed > 1.0e-6, fallback_dir_xy, default_dir_xy)
    foot_resist_dir_xy = torch.where(selected_speed > float(min_foot_speed_mps), foot_resist_dir_xy, fallback_dir_xy)

    force_mag = _sample_uniform_tuple(force_magnitude_range, (num_envs, 1), asset.device) * ramp
    downward_force = _sample_uniform_tuple(downward_force_range, (num_envs,), asset.device) * ramp
    forces = torch.zeros((num_envs, num_feet, 3), dtype=torch.float32, device=asset.device)
    forces[row_ids, selected_local_foot, :2] = foot_resist_dir_xy * force_mag
    forces[row_ids, selected_local_foot, 2] = -downward_force

    durations = _sample_uniform_tuple(duration_range_s, (num_envs,), asset.device)
    channel = _set_external_wrench_channel(
        env=env,
        channel_name="foot_resistance",
        env_ids=env_ids,
        body_ids=body_ids,
        forces=forces,
        torques=None,
        active_until_s=elapsed_s + durations,
    )

    if not channel["reported"]:
        print(
            "[INFO] A1 random foot resistance event active: "
            f"force={force_magnitude_range} N, downward={downward_force_range} N, "
            f"duration={duration_range_s} s, feet={tuple(asset_cfg.body_names or ())}, "
            f"ramp_start={start_after_s:.1f}s/{ramp_duration_s:.1f}s",
            flush=True,
        )
        channel["reported"] = True


def random_command_stop_reentry(
    env,
    env_ids: torch.Tensor,
    command_name: str = "base_velocity",
    stop_probability: float = 0.35,
    stop_duration_range_s: tuple[float, float] = (0.25, 1.20),
    start_after_s: float = 15.0,
    command_threshold: float = 0.08,
) -> None:
    """Force random moving envs to stand briefly, then let command resampling restart gait."""
    elapsed_s = float(env.common_step_counter) * float(env.step_dt)
    if elapsed_s < start_after_s:
        return

    command_term = env.command_manager.get_term(command_name)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=command_term.device)
    else:
        env_ids = env_ids.to(device=command_term.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return

    command = command_term.vel_command_b[env_ids]
    moving = torch.linalg.norm(command[:, :3], dim=1) > float(command_threshold)
    sampled = torch.rand(env_ids.numel(), device=command_term.device) < float(stop_probability)
    stop_env_ids = env_ids[moving & sampled]
    if stop_env_ids.numel() == 0:
        return

    zero_target = torch.zeros((int(stop_env_ids.numel()), 3), dtype=command_term.vel_command_b.dtype, device=command_term.device)
    if not _set_command_slew_target(command_term, stop_env_ids, zero_target):
        command_term.vel_command_b[stop_env_ids, :] = 0.0
    command_term.is_standing_env[stop_env_ids] = True
    if hasattr(command_term, "is_heading_env"):
        command_term.is_heading_env[stop_env_ids] = False
    command_term.time_left[stop_env_ids] = _sample_uniform_tuple(
        stop_duration_range_s, (int(stop_env_ids.numel()),), command_term.device
    )

    if not getattr(env, "_gogo_stop_reentry_reported", False):
        print(
            "[INFO] A1 random stop/re-entry command event active: "
            f"probability={stop_probability:.2f}, duration={stop_duration_range_s} s, "
            f"start_after={start_after_s:.1f}s",
            flush=True,
        )
        env._gogo_stop_reentry_reported = True


def install_command_slew_limiter(
    env,
    env_ids: torch.Tensor | None,
    command_name: str = "base_velocity",
    decel_time_range_s: tuple[float, float] = (0.7, 1.8),
    accel_time_range_s: tuple[float, float] = (0.0, 0.35),
    start_after_s: float = 0.0,
) -> None:
    """Install a per-step command limiter so resampled velocity commands ramp down instead of stepping."""

    command_term = env.command_manager.get_term(command_name)
    if getattr(command_term, "_gogo_command_slew_limiter_installed", False):
        return

    dtype = command_term.vel_command_b.dtype
    device = command_term.device
    ranges = command_term.cfg.ranges
    axis_limits = torch.tensor(
        [
            max(abs(float(ranges.lin_vel_x[0])), abs(float(ranges.lin_vel_x[1]))),
            max(abs(float(ranges.lin_vel_y[0])), abs(float(ranges.lin_vel_y[1]))),
            max(abs(float(ranges.ang_vel_z[0])), abs(float(ranges.ang_vel_z[1]))),
        ],
        dtype=dtype,
        device=device,
    ).unsqueeze(0)

    command_term._gogo_slew_target_b = command_term.vel_command_b.detach().clone()
    command_term._gogo_slew_filtered_b = command_term.vel_command_b.detach().clone()
    command_term._gogo_slew_axis_limits = torch.clamp(axis_limits, min=1.0e-6)
    command_term._gogo_slew_decel_range_s = tuple(float(value) for value in decel_time_range_s)
    command_term._gogo_slew_accel_range_s = tuple(float(value) for value in accel_time_range_s)
    command_term._gogo_slew_decel_s = _sample_uniform_tuple(
        command_term._gogo_slew_decel_range_s, (env.num_envs,), device
    ).to(dtype=dtype)
    command_term._gogo_slew_accel_s = _sample_uniform_tuple(
        command_term._gogo_slew_accel_range_s, (env.num_envs,), device
    ).to(dtype=dtype)
    command_term._gogo_slew_start_after_s = float(start_after_s)

    original_reset = command_term.reset
    original_compute = command_term.compute

    def _normalize_env_ids(ids):
        if ids is None or isinstance(ids, slice):
            return torch.arange(command_term.num_envs, dtype=torch.long, device=device)
        return torch.as_tensor(ids, dtype=torch.long, device=device)

    def _resample_slew_times(ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        command_term._gogo_slew_decel_s[ids] = _sample_uniform_tuple(
            command_term._gogo_slew_decel_range_s, (int(ids.numel()),), device
        ).to(dtype=dtype)
        command_term._gogo_slew_accel_s[ids] = _sample_uniform_tuple(
            command_term._gogo_slew_accel_range_s, (int(ids.numel()),), device
        ).to(dtype=dtype)

    def _reset_with_slew(env_ids=None):
        extras = original_reset(env_ids)
        norm_ids = _normalize_env_ids(env_ids)
        command_term._gogo_slew_target_b[norm_ids] = command_term.vel_command_b[norm_ids]
        if hasattr(command_term, "is_standing_env"):
            standing = command_term.is_standing_env[norm_ids]
            command_term._gogo_slew_target_b[norm_ids[standing], :] = 0.0
        _resample_slew_times(norm_ids)
        command_term._gogo_slew_filtered_b[norm_ids] = command_term._gogo_slew_target_b[norm_ids]
        command_term.vel_command_b[norm_ids] = command_term._gogo_slew_filtered_b[norm_ids]
        return extras

    def _compute_with_slew(dt: float):
        original_compute(dt)

        elapsed_s = float(env.common_step_counter) * float(env.step_dt)
        post_command = command_term.vel_command_b.detach()
        target_changed = torch.amax(torch.abs(post_command - command_term._gogo_slew_target_b), dim=1) > 1.0e-6
        if target_changed.any():
            changed_ids = target_changed.nonzero(as_tuple=False).flatten()
            command_term._gogo_slew_target_b[changed_ids] = post_command[changed_ids]
            _resample_slew_times(changed_ids)

        if hasattr(command_term, "is_standing_env"):
            standing_ids = command_term.is_standing_env.nonzero(as_tuple=False).flatten()
            if standing_ids.numel() > 0:
                command_term._gogo_slew_target_b[standing_ids, :] = 0.0

        if elapsed_s < command_term._gogo_slew_start_after_s:
            command_term._gogo_slew_filtered_b[:] = command_term._gogo_slew_target_b
            command_term.vel_command_b[:] = command_term._gogo_slew_filtered_b
            return

        target = command_term._gogo_slew_target_b
        filtered = command_term._gogo_slew_filtered_b
        same_direction = target * filtered >= 0.0
        slowing_or_reversing = (~same_direction) | (torch.abs(target) < torch.abs(filtered))
        rate_time_s = torch.where(
            slowing_or_reversing,
            command_term._gogo_slew_decel_s.unsqueeze(1),
            command_term._gogo_slew_accel_s.unsqueeze(1),
        )
        delta_raw = target - filtered
        limited = rate_time_s > 1.0e-6
        max_delta = command_term._gogo_slew_axis_limits * (float(dt) / torch.clamp(rate_time_s, min=1.0e-6))
        delta = torch.minimum(torch.maximum(delta_raw, -max_delta), max_delta)
        next_filtered = torch.where(limited, filtered + delta, target)
        close_to_target = torch.abs(next_filtered - target) <= 1.0e-5
        command_term._gogo_slew_filtered_b[:] = torch.where(close_to_target, target, next_filtered)
        command_term.vel_command_b[:] = command_term._gogo_slew_filtered_b

    command_term.reset = _reset_with_slew
    command_term.compute = _compute_with_slew
    command_term._gogo_command_slew_limiter_installed = True
    print(
        "[INFO] A1 command slew limiter active: "
        f"decel={decel_time_range_s} s, accel={accel_time_range_s} s, start_after={start_after_s:.1f}s",
        flush=True,
    )


def random_command_speed_transition(
    env,
    env_ids: torch.Tensor,
    command_name: str = "base_velocity",
    transition_probability: float = 0.45,
    high_speed_threshold: float = 1.0,
    low_scale_range: tuple[float, float] = (0.10, 0.35),
    low_speed_floor: float = 0.12,
    transition_duration_range_s: tuple[float, float] = (0.7, 1.8),
    start_after_s: float = 20.0,
) -> None:
    """Force moving commands into lower-speed targets, creating explicit high-to-low training samples."""

    elapsed_s = float(env.common_step_counter) * float(env.step_dt)
    if elapsed_s < start_after_s:
        return

    command_term = env.command_manager.get_term(command_name)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=command_term.device)
    else:
        env_ids = env_ids.to(device=command_term.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return

    current = command_term.vel_command_b[env_ids]
    planar_speed = torch.linalg.norm(current[:, :2], dim=1)
    yaw_speed = 0.35 * torch.abs(current[:, 2])
    fast = (planar_speed + yaw_speed) > float(high_speed_threshold)
    sampled = torch.rand(env_ids.numel(), device=command_term.device) < float(transition_probability)
    selected_env_ids = env_ids[fast & sampled]
    if selected_env_ids.numel() == 0:
        return

    selected_command = command_term.vel_command_b[selected_env_ids].detach().clone()
    scale = _sample_uniform_tuple(low_scale_range, (int(selected_env_ids.numel()), 1), command_term.device)
    target = selected_command * scale
    planar_target_norm = torch.linalg.norm(target[:, :2], dim=1, keepdim=True)
    planar_selected_norm = torch.linalg.norm(selected_command[:, :2], dim=1, keepdim=True)
    planar_dir = selected_command[:, :2] / torch.clamp(planar_selected_norm, min=1.0e-6)
    target[:, :2] = torch.where(
        planar_target_norm < float(low_speed_floor),
        planar_dir * float(low_speed_floor),
        target[:, :2],
    )
    yaw_floor = float(low_speed_floor) / 0.35
    yaw_low = (torch.abs(target[:, 2]) < yaw_floor) & (torch.abs(selected_command[:, 2]) > 1.0e-6)
    target[yaw_low, 2] = torch.sign(selected_command[yaw_low, 2]) * yaw_floor

    if not _set_command_slew_target(command_term, selected_env_ids, target):
        command_term.vel_command_b[selected_env_ids, :] = target
    if hasattr(command_term, "is_standing_env"):
        command_term.is_standing_env[selected_env_ids] = False
    if hasattr(command_term, "is_heading_env"):
        command_term.is_heading_env[selected_env_ids] = False
    command_term.time_left[selected_env_ids] = _sample_uniform_tuple(
        transition_duration_range_s, (int(selected_env_ids.numel()),), command_term.device
    )

    if not getattr(env, "_gogo_speed_transition_reported", False):
        print(
            "[INFO] A1 random high-to-low command transition event active: "
            f"probability={transition_probability:.2f}, high_threshold={high_speed_threshold:.2f}, "
            f"low_scale={low_scale_range}, duration={transition_duration_range_s} s",
            flush=True,
        )
        env._gogo_speed_transition_reported = True


def _set_command_slew_target(command_term, env_ids: torch.Tensor, target: torch.Tensor) -> bool:
    if not getattr(command_term, "_gogo_command_slew_limiter_installed", False):
        return False
    env_ids = env_ids.to(device=command_term.device, dtype=torch.long)
    target = target.to(device=command_term.device, dtype=command_term.vel_command_b.dtype)
    command_term._gogo_slew_target_b[env_ids] = target
    if hasattr(command_term, "_gogo_slew_decel_range_s"):
        command_term._gogo_slew_decel_s[env_ids] = _sample_uniform_tuple(
            command_term._gogo_slew_decel_range_s, (int(env_ids.numel()),), command_term.device
        ).to(dtype=command_term.vel_command_b.dtype)
    return True


def _sample_uniform_tuple(value_range: tuple[float, float], shape: tuple[int, ...], device) -> torch.Tensor:
    low, high = value_range
    return float(low) + (float(high) - float(low)) * torch.rand(shape, device=device)


def _install_external_wrench_hooks(env, asset) -> None:
    state = getattr(env, "_gogo_external_wrench_state", None)
    if state is not None:
        if state["asset"] is not asset:
            raise RuntimeError("GOGO external wrench events must target the same asset")
        return

    env._gogo_external_wrench_state = {
        "asset": asset,
        "num_bodies": int(asset.num_bodies if hasattr(asset, "num_bodies") else asset.num_objects),
        "channels": {},
    }

    original_write_data_to_sim = env.scene.write_data_to_sim

    def _write_data_to_sim_with_external_wrenches(scene_self):
        _clear_expired_external_wrenches(env)
        return original_write_data_to_sim()

    env.scene.write_data_to_sim = types.MethodType(_write_data_to_sim_with_external_wrenches, env.scene)

    original_reset_idx = env._reset_idx

    def _reset_idx_with_external_wrenches(env_self, reset_env_ids):
        state = env_self._gogo_external_wrench_state
        ids = reset_env_ids.to(device=asset.device, dtype=torch.long)
        for channel in state["channels"].values():
            channel["active_mask"][ids] = False
            channel["active_until_s"][ids] = 0.0
            channel["forces_w"][ids] = 0.0
            channel["torques_w"][ids] = 0.0
        state["asset"].permanent_wrench_composer.reset(ids)
        return original_reset_idx(reset_env_ids)

    env._reset_idx = types.MethodType(_reset_idx_with_external_wrenches, env)


def _get_external_wrench_channel(env, channel_name: str) -> dict[str, torch.Tensor | bool]:
    state = env._gogo_external_wrench_state
    channels = state["channels"]
    if channel_name not in channels:
        channels[channel_name] = {
            "active_until_s": torch.zeros(env.num_envs, dtype=torch.float32, device=state["asset"].device),
            "active_mask": torch.zeros(env.num_envs, dtype=torch.bool, device=state["asset"].device),
            "forces_w": torch.zeros((env.num_envs, state["num_bodies"], 3), dtype=torch.float32, device=state["asset"].device),
            "torques_w": torch.zeros((env.num_envs, state["num_bodies"], 3), dtype=torch.float32, device=state["asset"].device),
            "reported": False,
        }
    return channels[channel_name]


def _set_external_wrench_channel(
    env,
    channel_name: str,
    env_ids: torch.Tensor,
    body_ids,
    forces: torch.Tensor,
    torques: torch.Tensor | None,
    active_until_s: torch.Tensor,
) -> dict[str, torch.Tensor | bool]:
    channel = _get_external_wrench_channel(env, channel_name)
    state = env._gogo_external_wrench_state
    env_ids = env_ids.to(device=state["asset"].device, dtype=torch.long)
    body_ids_tensor = torch.as_tensor(body_ids, dtype=torch.long, device=state["asset"].device)
    row_ids = env_ids.unsqueeze(1).expand(-1, int(body_ids_tensor.numel()))
    col_ids = body_ids_tensor.unsqueeze(0).expand(int(env_ids.numel()), -1)

    channel["forces_w"][env_ids] = 0.0
    channel["torques_w"][env_ids] = 0.0
    channel["forces_w"][row_ids, col_ids] = forces
    if torques is not None:
        channel["torques_w"][row_ids, col_ids] = torques
    channel["active_until_s"][env_ids] = active_until_s
    channel["active_mask"][env_ids] = True
    _apply_external_wrench_composition(env, env_ids)
    return channel


def _apply_external_wrench_composition(env, env_ids: torch.Tensor) -> None:
    state = getattr(env, "_gogo_external_wrench_state", None)
    if state is None:
        return

    asset = state["asset"]
    env_ids = env_ids.to(device=asset.device, dtype=torch.long)
    forces = torch.zeros((int(env_ids.numel()), state["num_bodies"], 3), dtype=torch.float32, device=asset.device)
    torques = torch.zeros_like(forces)
    any_active = torch.zeros(int(env_ids.numel()), dtype=torch.bool, device=asset.device)
    for channel in state["channels"].values():
        forces += channel["forces_w"][env_ids]
        torques += channel["torques_w"][env_ids]
        any_active |= channel["active_mask"][env_ids]

    if torch.any(any_active):
        asset.permanent_wrench_composer.set_forces_and_torques(
            forces=forces,
            torques=torques,
            env_ids=env_ids,
            is_global=True,
        )
    else:
        asset.permanent_wrench_composer.reset(env_ids)


def _clear_expired_external_wrenches(env) -> None:
    state = getattr(env, "_gogo_external_wrench_state", None)
    if state is None:
        return

    now_s = float(env._sim_step_counter) * float(env.physics_dt)
    update_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=state["asset"].device)
    for channel in state["channels"].values():
        expired = channel["active_mask"] & (channel["active_until_s"] <= now_s)
        if torch.any(expired):
            env_ids = torch.nonzero(expired, as_tuple=False).flatten()
            channel["active_mask"][env_ids] = False
            channel["active_until_s"][env_ids] = 0.0
            channel["forces_w"][env_ids] = 0.0
            channel["torques_w"][env_ids] = 0.0
            update_mask[env_ids] = True
    if torch.any(update_mask):
        _apply_external_wrench_composition(env, torch.nonzero(update_mask, as_tuple=False).flatten())


def normalized_contact_forces(
    env,
    sensor_cfg: SceneEntityCfg,
    force_range: tuple[float, float] = (0.0, 50.0),
) -> torch.Tensor:
    """Return contact forces scaled like DreamWaQ privileged observations."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].reshape(env.num_envs, -1)
    force_min, force_max = force_range
    scale = 2.0 / (force_max - force_min)
    shift = 0.5 * (force_max + force_min)
    return (forces - shift) * scale


def dreamwaq_foot_clearance_body_frame(
    env,
    asset_cfg: SceneEntityCfg,
    desired_clearance: float = -0.20,
) -> torch.Tensor:
    """公开 DreamWaQ 的机身坐标足端 clearance 惩罚。"""

    asset = env.scene[asset_cfg.name]
    foot_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    root_pos_w = asset.data.root_pos_w.unsqueeze(1)
    foot_vel_w = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :]
    root_vel_w = getattr(asset.data, "root_lin_vel_w", None)
    if root_vel_w is not None:
        foot_vel_w = foot_vel_w - root_vel_w.unsqueeze(1)
    root_quat = asset.data.root_quat_w.unsqueeze(1).expand(-1, foot_pos_w.shape[1], -1)
    foot_pos_b = math_utils.quat_apply_inverse(root_quat, foot_pos_w - root_pos_w)
    foot_vel_b = math_utils.quat_apply_inverse(root_quat, foot_vel_w)
    height_error = torch.square(foot_pos_b[..., 2] - float(desired_clearance))
    lateral_speed = torch.linalg.norm(foot_vel_b[..., :2], dim=-1)
    return torch.sum(height_error * lateral_speed, dim=1)


def stumble_penalty(
    env,
    sensor_cfg: SceneEntityCfg,
    threshold_ratio: float = 5.0,
) -> torch.Tensor:
    """惩罚足端水平冲击明显大于竖直支撑力的绊倒接触。"""

    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    horizontal = torch.linalg.norm(forces[..., :2], dim=-1)
    vertical = torch.abs(forces[..., 2])
    return torch.any(horizontal > float(threshold_ratio) * vertical, dim=1).to(dtype=forces.dtype)



def rear_hip_limit_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    limit: float = 0.4,
) -> torch.Tensor:
    """Penalize rear hip joints outside the reference +/-0.4 rad envelope."""
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    return ((joint_pos > float(limit)) | (joint_pos < -float(limit))).any(dim=1).to(dtype=joint_pos.dtype)


def reference_base_height_l1(
    env,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
) -> torch.Tensor:
    """A1 terrain-relative squared height error; retain the legacy function name.

    The measurement is the root height minus the mean of finite local terrain
    ray hits, matching the AMP state contract. The reward manager applies a
    negative weight to this squared error. The local GO2 fork uses L1 instead.
    """
    measured_height = amp_base_height(env, asset_cfg=asset_cfg, sensor_cfg=sensor_cfg).squeeze(-1)
    return torch.square(measured_height - float(target_height))


def dreamwaq_joint_acc_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """按策略步长计算 DreamWaQ 的关节加速度惩罚。"""

    asset = env.scene[asset_cfg.name]
    current = asset.data.joint_vel[:, asset_cfg.joint_ids]
    previous = getattr(env, "_gogo_dreamwaq_prev_joint_vel", None)
    if previous is None or previous.shape != current.shape:
        env._gogo_dreamwaq_prev_joint_vel = current.detach().clone()
        return torch.zeros(current.shape[0], dtype=current.dtype, device=current.device)

    acceleration = (current - previous) / float(env.step_dt)
    episode_length = getattr(env, "episode_length_buf", None)
    if episode_length is not None:
        first_step = episode_length.to(device=current.device) <= 1
        acceleration = torch.where(first_step.unsqueeze(1), torch.zeros_like(acceleration), acceleration)
    env._gogo_dreamwaq_prev_joint_vel = current.detach().clone()
    return torch.sum(torch.square(acceleration), dim=1)


def base_pose_fall(
    env,
    min_base_height: float = 0.08,
    max_pitch_projected: float = 0.85,
    max_roll_projected: float = 0.75,
    grace_time_s: float = 0.20,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the base is clearly fallen, without reading contact forces."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])
    low_base = root_pos[:, 2] < min_base_height
    bad_attitude = (gravity_xy[:, 0] > max_pitch_projected) | (gravity_xy[:, 1] > max_roll_projected)
    past_grace = env.episode_length_buf.to(torch.float32) * env.step_dt > grace_time_s
    return past_grace & (low_base | bad_attitude)


def trot_phase(
    env,
    command_name: str = "base_velocity",
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    command_threshold: float = 0.05,
):
    """Return sin/cos phase generated from command-dependent trot frequency."""
    phase = _trot_phase_scalar(env, command_name=command_name, f_min=f_min, f_max=f_max, gain=gain)
    active = _active_command_mask(env, command_name, command_threshold)
    phase = torch.where(active > 0.0, phase, torch.zeros_like(phase))
    angle = 2.0 * math.pi * phase
    return torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)


def _trot_phase_scalar(
    env,
    command_name: str = "base_velocity",
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
):
    command = env.command_manager.get_command(command_name)
    planar_speed = torch.linalg.norm(command[:, :2], dim=1)
    yaw_speed = 0.35 * command[:, 2].abs()
    frequency = torch.clamp(f_min + gain * (planar_speed + yaw_speed), min=f_min, max=f_max)
    return torch.remainder(env.episode_length_buf.to(torch.float32) * env.step_dt * frequency, 1.0)


def _trot_leg_phases(
    env,
    command_name: str,
    f_min: float,
    f_max: float,
    gain: float,
    phase_offsets: tuple[float, ...],
) -> torch.Tensor:
    phase = _trot_phase_scalar(env, command_name=command_name, f_min=f_min, f_max=f_max, gain=gain)
    offsets = torch.tensor(phase_offsets, dtype=torch.float32, device=phase.device)
    return torch.remainder(phase.unsqueeze(1) + offsets.unsqueeze(0), 1.0)


def _transition_tolerant_swing_gate(
    leg_phase: torch.Tensor,
    swing_gate: torch.Tensor,
    swing_start_tolerance: float,
    swing_end_tolerance: float,
    transition_sharpness: float,
) -> torch.Tensor:
    if swing_start_tolerance <= 0.0 and swing_end_tolerance <= 0.0:
        return swing_gate
    start = min(max(float(swing_start_tolerance), 0.0), 0.24)
    end = min(max(float(swing_end_tolerance), 0.0), 0.24)
    sharpness = max(float(transition_sharpness), 1.0)
    mid_swing = torch.sigmoid(sharpness * (leg_phase - start)) * torch.sigmoid(
        sharpness * (0.5 - end - leg_phase)
    )
    return swing_gate * mid_swing


def _trot_swing_stance_gates(
    env,
    command_name: str,
    f_min: float,
    f_max: float,
    gain: float,
    phase_offsets: tuple[float, ...],
    gate_sharpness: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    leg_phase = _trot_leg_phases(env, command_name, f_min, f_max, gain, phase_offsets)
    swing_gate = torch.sigmoid(gate_sharpness * torch.sin(2.0 * math.pi * leg_phase))
    return swing_gate, 1.0 - swing_gate


def _active_command_mask(env, command_name: str, command_threshold: float) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    return (torch.linalg.norm(command[:, :3], dim=1) > command_threshold).to(torch.float32)


def _foot_contact(env, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    return torch.max(torch.linalg.norm(net_forces, dim=-1), dim=1)[0] > threshold


def trot_phase_contact_reward(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    contact_threshold: float = 1.0,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Reward stance feet in contact and swing feet out of contact for a trot phase."""
    del asset_cfg
    swing_gate, stance_gate = _trot_swing_stance_gates(
        env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness
    )
    contact = _foot_contact(env, sensor_cfg, contact_threshold).to(torch.float32)
    active = _active_command_mask(env, command_name, command_threshold)
    phase_score = stance_gate * contact + swing_gate * (1.0 - contact)
    return active * torch.mean(phase_score, dim=1)


def directional_swing_foot_contact_penalty(
    env,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    contact_threshold: float = 0.5,
    min_directional_command_x: float = 0.10,
    forward_foot_weights: tuple[float, ...] = (1.15, 1.55, 1.15, 1.55),
    backward_foot_weights: tuple[float, ...] = (1.55, 1.15, 1.55, 1.15),
    neutral_foot_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
    normalize_by_phase: bool = False,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
    swing_start_tolerance: float = 0.0,
    swing_end_tolerance: float = 0.0,
    transition_sharpness: float = 45.0,
    half_life_iterations: float = 120.0,
    ppo_steps_per_iteration: int = 32,
) -> torch.Tensor:
    """Penalize contact-force hits while a foot is phase-gated as swing."""
    command = env.command_manager.get_command(command_name)
    leg_phase = _trot_leg_phases(env, command_name, f_min, f_max, gain, phase_offsets)
    swing_gate = torch.sigmoid(gate_sharpness * torch.sin(2.0 * math.pi * leg_phase))
    swing_gate = _transition_tolerant_swing_gate(
        leg_phase, swing_gate, swing_start_tolerance, swing_end_tolerance, transition_sharpness
    )
    active = (torch.linalg.norm(command[:, :3], dim=1) > float(command_threshold)).to(dtype=swing_gate.dtype)
    contact = _foot_contact(env, sensor_cfg, contact_threshold).to(dtype=swing_gate.dtype)

    num_feet = int(contact.shape[1])
    forward_weights = torch.as_tensor(forward_foot_weights, dtype=swing_gate.dtype, device=swing_gate.device)
    backward_weights = torch.as_tensor(backward_foot_weights, dtype=swing_gate.dtype, device=swing_gate.device)
    neutral_weights = torch.as_tensor(neutral_foot_weights, dtype=swing_gate.dtype, device=swing_gate.device)
    if forward_weights.numel() != num_feet or backward_weights.numel() != num_feet or neutral_weights.numel() != num_feet:
        raise ValueError(f"directional_swing_foot_contact_penalty expected {num_feet} foot weights")

    forward_weights = forward_weights.reshape(1, num_feet)
    backward_weights = backward_weights.reshape(1, num_feet)
    neutral_weights = neutral_weights.reshape(1, num_feet)
    forward_cmd = command[:, 0] > float(min_directional_command_x)
    backward_cmd = command[:, 0] < -float(min_directional_command_x)
    weights = torch.where(
        forward_cmd.unsqueeze(1),
        forward_weights,
        torch.where(backward_cmd.unsqueeze(1), backward_weights, neutral_weights),
    )

    weighted_contact = active.unsqueeze(1) * swing_gate * contact * weights
    penalty = torch.sum(weighted_contact, dim=1)
    if normalize_by_phase:
        normalizer = torch.clamp(torch.sum(active.unsqueeze(1) * swing_gate * weights, dim=1), min=1.0)
        penalty = penalty / normalizer

    schedule = paper_penalty_schedule_multiplier(
        env,
        half_life_iterations=half_life_iterations,
        ppo_steps_per_iteration=ppo_steps_per_iteration,
    ).to(device=penalty.device, dtype=penalty.dtype)
    return penalty * schedule


def swing_foot_clearance_reward(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    target_height: float = 0.08,
    std: float = 0.35,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Reward swing feet for clearing the ground instead of skimming it."""
    asset = env.scene[asset_cfg.name]
    swing_gate, _ = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    clearance_deficit = torch.clamp(target_height - foot_z, min=0.0) / target_height
    weighted_error = active * swing_gate * torch.square(clearance_deficit)
    normalizer = torch.clamp(torch.sum(active * swing_gate, dim=1), min=1.0)
    return active.squeeze(1) * torch.exp(-torch.sum(weighted_error, dim=1) / (normalizer * std))


def swing_foot_drag_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    contact_threshold: float = 1.0,
    clearance: float = 0.055,
    velocity_scale: float = 3.0,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
    swing_start_tolerance: float = 0.0,
    swing_end_tolerance: float = 0.0,
    transition_sharpness: float = 45.0,
) -> torch.Tensor:
    """Penalize swing feet that touch or skim the ground while moving forward."""
    asset = env.scene[asset_cfg.name]
    leg_phase = _trot_leg_phases(env, command_name, f_min, f_max, gain, phase_offsets)
    swing_gate = torch.sigmoid(gate_sharpness * torch.sin(2.0 * math.pi * leg_phase))
    swing_gate = _transition_tolerant_swing_gate(
        leg_phase, swing_gate, swing_start_tolerance, swing_end_tolerance, transition_sharpness
    )
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    contact = _foot_contact(env, sensor_cfg, contact_threshold).to(torch.float32)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_planar_vel = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    clearance_deficit = torch.clamp(clearance - foot_z, min=0.0) / clearance
    skim = clearance_deficit * torch.tanh(velocity_scale * foot_planar_vel)
    return torch.sum(active * swing_gate * (contact + skim), dim=1)


def phase_swing_foot_drag_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    clearance: float = 0.055,
    velocity_scale: float = 3.0,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Penalize swing feet that skim the ground without reading foot contact forces."""
    asset = env.scene[asset_cfg.name]
    swing_gate, _ = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_planar_vel = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    clearance_deficit = torch.clamp(clearance - foot_z, min=0.0) / clearance
    skim = clearance_deficit * torch.tanh(velocity_scale * foot_planar_vel)
    return torch.sum(active * swing_gate * skim, dim=1)


def phase_swing_foot_lift_reward(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    min_height: float = 0.012,
    target_height: float = 0.042,
    foot_radius: float = 0.012,
    velocity_scale: float = 3.0,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Reward phase-swing feet for getting clearly above the floor."""
    asset = env.scene[asset_cfg.name]
    swing_gate, _ = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_clearance = torch.clamp(foot_z - foot_radius, min=0.0)
    target_clearance = max(target_height - foot_radius, 1.0e-6)
    min_clearance = min(max(min_height - foot_radius, 0.0), target_clearance)
    early_lift = 0.35 * torch.clamp(foot_clearance / max(min_clearance, 1.0e-6), 0.0, 1.0)
    high_lift = 0.65 * torch.clamp(
        (foot_clearance - min_clearance) / max(target_clearance - min_clearance, 1.0e-6),
        0.0,
        1.0,
    )
    lift_score = torch.clamp(early_lift + high_lift, 0.0, 1.0)
    foot_planar_vel = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    moving_weight = torch.tanh(velocity_scale * foot_planar_vel)
    weighted_score = active * swing_gate * lift_score
    normalizer = torch.clamp(torch.sum(active * swing_gate, dim=1), min=1.0)
    return active.squeeze(1) * torch.sum(weighted_score * moving_weight, dim=1) / normalizer


def phase_swing_foot_up_velocity_reward(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    target_up_speed: float = 0.18,
    foot_radius: float = 0.012,
    max_clearance: float = 0.060,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Reward swing feet for moving upward while they are still near the floor."""
    asset = env.scene[asset_cfg.name]
    swing_gate, _ = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_clearance = torch.clamp(foot_z - foot_radius, min=0.0)
    near_floor = torch.clamp(1.0 - foot_clearance / max(max_clearance, 1.0e-6), min=0.0, max=1.0)
    up_speed = torch.clamp(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, 2], min=0.0, max=target_up_speed)
    up_score = up_speed / max(target_up_speed, 1.0e-6)
    normalizer = torch.clamp(torch.sum(active * swing_gate, dim=1), min=1.0)
    return torch.sum(active * swing_gate * near_floor * up_score, dim=1) / normalizer


def phase_swing_foot_low_height_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    foot_radius: float = 0.012,
    clearance: float = 0.018,
    velocity_scale: float = 6.0,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Penalize phase-swing feet that move while staying close to the floor."""
    asset = env.scene[asset_cfg.name]
    swing_gate, _ = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_clearance = torch.clamp(foot_z - foot_radius, min=0.0)
    low_height = torch.clamp((clearance - foot_clearance) / max(clearance, 1.0e-6), min=0.0, max=1.0)
    foot_planar_vel = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    moving = torch.tanh(velocity_scale * foot_planar_vel)
    normalizer = torch.clamp(torch.sum(active * swing_gate, dim=1), min=1.0)
    return torch.sum(active * swing_gate * low_height * moving, dim=1) / normalizer


def phase_swing_foot_low_height_pose_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    foot_radius: float = 0.012,
    clearance: float = 0.020,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Penalize low phase-swing feet even when the policy tries to slow-slide them."""
    asset = env.scene[asset_cfg.name]
    swing_gate, _ = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_clearance = torch.clamp(foot_z - foot_radius, min=0.0)
    low_height = torch.clamp((clearance - foot_clearance) / max(clearance, 1.0e-6), min=0.0, max=1.0)
    normalizer = torch.clamp(torch.sum(active * swing_gate, dim=1), min=1.0)
    return torch.sum(active * swing_gate * low_height, dim=1) / normalizer


def moving_foot_low_height_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    foot_radius: float = 0.012,
    clearance: float = 0.018,
    velocity_scale: float = 6.0,
) -> torch.Tensor:
    """Penalize moving feet that stay close to the floor, independent of phase."""
    asset = env.scene[asset_cfg.name]
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_clearance = torch.clamp(foot_z - foot_radius, min=0.0)
    low_height = torch.clamp((clearance - foot_clearance) / max(clearance, 1.0e-6), min=0.0, max=1.0)
    foot_planar_vel = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    moving = torch.tanh(velocity_scale * foot_planar_vel)
    return torch.mean(active * low_height * moving, dim=1)


def commanded_feet_air_time_reward(
    env,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    threshold: float = 0.08,
    max_air_time: float = 0.22,
) -> torch.Tensor:
    """Reward nonzero command steps with useful air time, including yaw-only commands."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    useful_air_time = torch.clamp(last_air_time, max=max_air_time) - threshold
    command = env.command_manager.get_command(command_name)
    active = (torch.linalg.norm(command[:, :3], dim=1) > command_threshold).to(torch.float32)
    return active * torch.sum(useful_air_time * first_contact, dim=1)


def contact_foot_slide_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    contact_threshold: float = 0.5,
) -> torch.Tensor:
    """Penalize any contacted foot sliding laterally under a nonzero command."""
    asset = env.scene[asset_cfg.name]
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    contact = _foot_contact(env, sensor_cfg, contact_threshold).to(torch.float32)
    foot_planar_vel = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    return torch.mean(active * contact * foot_planar_vel, dim=1)


def stand_still_foot_vel_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize foot jitter when the commanded base velocity is zero."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    standing = (torch.linalg.norm(command[:, :3], dim=1) < command_threshold).to(torch.float32)
    foot_planar_vel = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    return standing * torch.sum(torch.square(foot_planar_vel), dim=1)


def track_lin_vel_xy_exp_anisotropic(
    env,
    std: float,
    std_y: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track body-frame XY velocity with independent X and Y error widths."""
    for width in (std, std_y):
        if not math.isfinite(width) or width <= 0.0:
            raise ValueError("Velocity tracking widths must be finite and positive")
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    error = command[:, :2] - asset.data.root_lin_vel_b[:, :2]
    return torch.exp(-torch.square(error[:, 0] / std) - torch.square(error[:, 1] / std_y))


def yaw_hold_low_speed_l2(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    linear_speed_threshold: float = 0.15,
    yaw_command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize body yaw rate when the command is stationary or very slow.

    The gate leaves intentional yaw commands and normal locomotion untouched;
    it only suppresses an uncommanded yaw drift near the standing condition.
    """
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    low_linear_speed = torch.linalg.norm(command[:, :2], dim=1) < float(linear_speed_threshold)
    no_yaw_command = torch.abs(command[:, 2]) < float(yaw_command_threshold)
    hold_mask = (low_linear_speed & no_yaw_command).to(asset.data.root_ang_vel_b.dtype)
    return hold_mask * torch.square(asset.data.root_ang_vel_b[:, 2])


def yaw_hold_no_command_l2(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    yaw_command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize uncommanded yaw drift at every commanded linear speed."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    no_yaw_command = torch.abs(command[:, 2]) < float(yaw_command_threshold)
    yaw_residual = asset.data.root_ang_vel_b[:, 2] - command[:, 2]
    return no_yaw_command.to(asset.data.root_ang_vel_b.dtype) * torch.square(yaw_residual)


def yaw_or_backward_low_foot_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    min_backward_command: float = 0.05,
    min_yaw_command_abs: float = 0.12,
    foot_radius: float = 0.012,
    clearance: float = 0.016,
    velocity_scale: float = 6.0,
) -> torch.Tensor:
    """Penalize low moving feet during backup and yaw commands."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    active = ((command[:, 0] < -min_backward_command) | (torch.abs(command[:, 2]) > min_yaw_command_abs)).to(
        torch.float32
    )
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_clearance = torch.clamp(foot_z - foot_radius, min=0.0)
    low_height = torch.clamp((clearance - foot_clearance) / max(clearance, 1.0e-6), min=0.0, max=1.0)
    foot_planar_vel = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    moving = torch.tanh(velocity_scale * foot_planar_vel)
    return active * torch.mean(low_height * moving, dim=1)


def yaw_or_backward_swing_foot_lift_reward(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    min_backward_command: float = 0.05,
    min_yaw_command_abs: float = 0.12,
    foot_radius: float = 0.012,
    min_height: float = 0.024,
    target_height: float = 0.058,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Reward clear swing feet specifically for backing-up and yaw commands."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    active = ((command[:, 0] < -min_backward_command) | (torch.abs(command[:, 2]) > min_yaw_command_abs)).to(
        torch.float32
    )
    swing_gate, _ = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_clearance = torch.clamp(foot_z - foot_radius, min=0.0)
    min_clearance = max(min_height - foot_radius, 0.0)
    target_clearance = max(target_height - foot_radius, min_clearance + 1.0e-6)
    lift_score = torch.clamp((foot_clearance - min_clearance) / (target_clearance - min_clearance), 0.0, 1.0)
    normalizer = torch.clamp(torch.sum(swing_gate, dim=1), min=1.0)
    return active * torch.sum(swing_gate * lift_score, dim=1) / normalizer


def yaw_or_backward_swing_foot_low_height_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    min_backward_command: float = 0.05,
    min_yaw_command_abs: float = 0.12,
    foot_radius: float = 0.012,
    clearance: float = 0.026,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Penalize backing-up/yaw swing feet that remain near the floor."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    active = ((command[:, 0] < -min_backward_command) | (torch.abs(command[:, 2]) > min_yaw_command_abs)).to(
        torch.float32
    )
    swing_gate, _ = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_clearance = torch.clamp(foot_z - foot_radius, min=0.0)
    low_height = torch.clamp((clearance - foot_clearance) / max(clearance, 1.0e-6), min=0.0, max=1.0)
    normalizer = torch.clamp(torch.sum(swing_gate, dim=1), min=1.0)
    return active * torch.sum(swing_gate * low_height, dim=1) / normalizer


def swing_foot_height_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    max_height: float = 0.075,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Penalize exaggerated swing height after the foot has enough clearance."""
    asset = env.scene[asset_cfg.name]
    swing_gate, _ = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    excess = torch.clamp(foot_z - max_height, min=0.0) / max_height
    normalizer = torch.clamp(torch.sum(active * swing_gate, dim=1), min=1.0)
    return torch.sum(active * swing_gate * torch.square(excess), dim=1) / normalizer


def stance_foot_slip_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    contact_threshold: float = 1.0,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Penalize planted feet sliding across the ground."""
    asset = env.scene[asset_cfg.name]
    _, stance_gate = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    stance_weight = torch.where(active > 0.0, stance_gate, torch.ones_like(stance_gate))
    contact = _foot_contact(env, sensor_cfg, contact_threshold).to(torch.float32)
    foot_planar_vel = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    return torch.sum(stance_weight * contact * foot_planar_vel, dim=1)


def phase_stance_foot_slip_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Penalize phase-stance feet sliding without reading foot contact forces."""
    asset = env.scene[asset_cfg.name]
    _, stance_gate = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    active = _active_command_mask(env, command_name, command_threshold).unsqueeze(1)
    stance_weight = torch.where(active > 0.0, stance_gate, torch.ones_like(stance_gate))
    foot_planar_vel = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    normalizer = torch.clamp(torch.sum(stance_weight, dim=1), min=1.0)
    return torch.sum(stance_weight * foot_planar_vel, dim=1) / normalizer


def trot_pair_timing_reward(
    env,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """Reward FL/RR and FR/RL diagonal pairs for synchronized trot contacts."""
    contact = _foot_contact(env, sensor_cfg, contact_threshold).to(torch.float32)
    active = _active_command_mask(env, command_name, command_threshold)
    diagonal_sync = 1.0 - 0.5 * (torch.abs(contact[:, 0] - contact[:, 1]) + torch.abs(contact[:, 2] - contact[:, 3]))
    off_diagonal_async = 0.25 * (
        torch.abs(contact[:, 0] - contact[:, 2])
        + torch.abs(contact[:, 0] - contact[:, 3])
        + torch.abs(contact[:, 1] - contact[:, 2])
        + torch.abs(contact[:, 1] - contact[:, 3])
    )
    return active * diagonal_sync * off_diagonal_async


def stand_still_joint_deviation_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize joint motion away from default pose when the velocity command is zero."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    standing = (torch.linalg.norm(command[:, :3], dim=1) < command_threshold).to(torch.float32)
    joint_error = torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids])
    return standing * torch.sum(joint_error, dim=1)


def moving_hip_deviation_low_terrain_l1(
    env,
    command_name: str,
    max_active_terrain_level: int = 1,
    command_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize moving hip deviation only on low terrain levels."""

    asset = env.scene[asset_cfg.name]
    angle = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    penalty = torch.sum(torch.abs(angle), dim=1)
    command = env.command_manager.get_command(command_name)
    moving = torch.linalg.norm(command[:, :3], dim=1) >= float(command_threshold)
    terrain_levels = getattr(env.scene.terrain, "terrain_levels", None)
    if terrain_levels is None:
        low_terrain = torch.ones_like(moving)
    else:
        low_terrain = terrain_levels <= int(max_active_terrain_level)
    return penalty * moving.to(penalty.dtype) * low_terrain.to(penalty.dtype)


def stand_still_action_penalty(
    env,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize residual actions when the velocity command is zero."""
    command = env.command_manager.get_command(command_name)
    standing = (torch.linalg.norm(command[:, :3], dim=1) < command_threshold).to(torch.float32)
    return standing * torch.sum(torch.square(env.action_manager.action), dim=1)


def stand_still_joint_vel_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize joint chatter when the commanded base velocity is zero."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    standing = (torch.linalg.norm(command[:, :3], dim=1) < command_threshold).to(torch.float32)
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return standing * torch.sum(torch.square(joint_vel), dim=1)


def joint_deviation_l2(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
    moving_scale: float = 1.0,
    standing_scale: float = 2.0,
    joint_weights: tuple[float, ...] | None = None,
) -> torch.Tensor:
    """Penalize large posture excursions from the nominal standing pose."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    standing = torch.linalg.norm(command[:, :3], dim=1) < command_threshold
    scale = torch.where(
        standing,
        torch.full_like(command[:, 0], standing_scale),
        torch.full_like(command[:, 0], moving_scale),
    )
    joint_error = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    if joint_weights is not None:
        weights = torch.tensor(joint_weights, dtype=joint_error.dtype, device=joint_error.device)
        if weights.numel() != joint_error.shape[1]:
            raise ValueError(f"joint_weights has {weights.numel()} values, expected {joint_error.shape[1]}.")
        joint_error = joint_error * weights.unsqueeze(0)
    return scale * torch.sum(torch.square(joint_error), dim=1)


def a1_pace_hip_abduction_symmetry_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    front_rear_weight: float = 0.5,
) -> torch.Tensor:
    """Penalize asymmetric A1 hip-abduction posture in FL/FR/RL/RR joint order."""
    asset = env.scene[asset_cfg.name]
    hip_pos = asset.data.joint_pos[:, asset_cfg.joint_ids][:, :4]
    if hip_pos.shape[1] != 4:
        raise ValueError("a1_pace_hip_abduction_symmetry_penalty expects the first four joints to be FL/FR/RL/RR hips.")

    fl_hip, fr_hip, rl_hip, rr_hip = hip_pos.unbind(dim=1)
    left_right_mirror = torch.square(fl_hip + fr_hip) + torch.square(rl_hip + rr_hip)
    same_side_front_rear = torch.square(fl_hip - rl_hip) + torch.square(fr_hip - rr_hip)
    return left_right_mirror + float(front_rear_weight) * same_side_front_rear


def _a1_pace_leg_vectors(joint_data: torch.Tensor) -> torch.Tensor:
    """Return leg vectors in FL/FR/RL/RR order from A1 PACE joint order."""
    if joint_data.shape[-1] != 12:
        raise ValueError(f"A1 PACE leg symmetry expects 12 joints, got {joint_data.shape[-1]}.")
    return torch.stack(
        (
            joint_data[..., [0, 4, 8]],
            joint_data[..., [1, 5, 9]],
            joint_data[..., [2, 6, 10]],
            joint_data[..., [3, 7, 11]],
        ),
        dim=-2,
    )


def _a1_pace_symmetry_command_weight(
    env,
    command_name: str,
    min_weight: float,
    lateral_scale: float,
    yaw_scale: float,
) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    weight = 1.0 - float(lateral_scale) * torch.abs(command[:, 1]) - float(yaw_scale) * torch.abs(command[:, 2])
    return torch.clamp(weight, min=float(min_weight), max=1.0)


def _a1_pace_leg_symmetry_error(
    leg_data: torch.Tensor,
    front_rear_weight: float,
    diagonal_weight: float,
) -> torch.Tensor:
    mirror_sign = torch.tensor([-1.0, 1.0, 1.0], dtype=leg_data.dtype, device=leg_data.device)
    fl, fr, rl, rr = leg_data.unbind(dim=1)
    left_right = torch.sum(torch.square(fl - mirror_sign * fr), dim=1) + torch.sum(
        torch.square(rl - mirror_sign * rr), dim=1
    )
    front_rear = torch.sum(torch.square(fl - rl), dim=1) + torch.sum(torch.square(fr - rr), dim=1)
    diagonal = torch.sum(torch.square(fl - mirror_sign * rr), dim=1) + torch.sum(
        torch.square(fr - mirror_sign * rl), dim=1
    )
    return left_right + float(front_rear_weight) * front_rear + float(diagonal_weight) * diagonal


def a1_pace_leg_joint_symmetry_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    front_rear_weight: float = 0.25,
    diagonal_weight: float = 0.15,
    min_command_weight: float = 0.35,
    lateral_command_scale: float = 0.80,
    yaw_command_scale: float = 0.50,
) -> torch.Tensor:
    """Penalize asymmetric whole-leg posture without targeting any single leg."""
    asset = env.scene[asset_cfg.name]
    joint_delta = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    leg_delta = _a1_pace_leg_vectors(joint_delta)
    command_weight = _a1_pace_symmetry_command_weight(
        env,
        command_name=command_name,
        min_weight=min_command_weight,
        lateral_scale=lateral_command_scale,
        yaw_scale=yaw_command_scale,
    )
    return command_weight * _a1_pace_leg_symmetry_error(leg_delta, front_rear_weight, diagonal_weight)


def a1_pace_action_symmetry_penalty(
    env,
    command_name: str = "base_velocity",
    front_rear_weight: float = 0.20,
    diagonal_weight: float = 0.10,
    min_command_weight: float = 0.35,
    lateral_command_scale: float = 0.80,
    yaw_command_scale: float = 0.50,
    use_action_rate: bool = False,
) -> torch.Tensor:
    """Penalize asymmetric policy actions or action rates across all four legs."""
    action = env.action_manager.action
    if use_action_rate:
        action = action - env.action_manager.prev_action
    leg_action = _a1_pace_leg_vectors(action)
    command_weight = _a1_pace_symmetry_command_weight(
        env,
        command_name=command_name,
        min_weight=min_command_weight,
        lateral_scale=lateral_command_scale,
        yaw_scale=yaw_command_scale,
    )
    return command_weight * _a1_pace_leg_symmetry_error(leg_action, front_rear_weight, diagonal_weight)


def commanded_backward_joint_deviation_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    min_backward_command: float = 0.06,
    allowances: float | tuple[float, ...] = 0.35,
) -> torch.Tensor:
    """Penalize front-leg over-folding specifically while backing up."""
    asset = env.scene[asset_cfg.name]
    command_x = env.command_manager.get_command(command_name)[:, 0]
    active = (command_x < -min_backward_command).to(torch.float32)

    joint_error = torch.abs(
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    allowance_values = torch.as_tensor(allowances, dtype=joint_error.dtype, device=joint_error.device)
    if allowance_values.ndim == 0:
        allowance_values = allowance_values.expand(joint_error.shape[1])
    if allowance_values.numel() != joint_error.shape[1]:
        raise ValueError(f"allowances has {allowance_values.numel()} values, expected {joint_error.shape[1]}.")
    excess = torch.clamp(joint_error - allowance_values.unsqueeze(0), min=0.0)
    return active * torch.sum(torch.square(excess), dim=1)


def commanded_backward_pitch_excess_penalty(
    env,
    command_name: str = "base_velocity",
    min_backward_command: float = 0.06,
    pitch_allowance: float = 0.10,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize excessive absolute pitch only while backing up."""
    asset = env.scene[asset_cfg.name]
    command_x = env.command_manager.get_command(command_name)[:, 0]
    active = (command_x < -min_backward_command).to(torch.float32)
    _, pitch, _ = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    excess = torch.clamp(torch.abs(pitch) - float(pitch_allowance), min=0.0)
    return active * torch.square(excess)


def commanded_backward_low_base_penalty(
    env,
    command_name: str = "base_velocity",
    min_backward_command: float = 0.08,
    soft_height: float = 0.285,
    hard_height: float = 0.185,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize backing-up policies before they settle into a seated low-base pose."""
    asset = env.scene[asset_cfg.name]
    command_x = env.command_manager.get_command(command_name)[:, 0]
    active = (command_x < -float(min_backward_command)).to(torch.float32)
    root_z = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    scale = max(float(soft_height) - float(hard_height), 1.0e-6)
    low_base = torch.clamp((float(soft_height) - root_z) / scale, min=0.0, max=1.0)
    return active * torch.square(low_base)


def commanded_backward_rear_foot_under_body_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    min_backward_command: float = 0.08,
    rear_foot_indices: tuple[int, ...] = (1, 3),
    max_rear_foot_x: float = -0.02,
    x_scale: float = 0.12,
    contact_threshold: float = 0.5,
) -> torch.Tensor:
    """Penalize contacted rear feet that move too far under the trunk while backing up."""
    asset = env.scene[asset_cfg.name]
    command_x = env.command_manager.get_command(command_name)[:, 0]
    active = (command_x < -float(min_backward_command)).to(torch.float32)

    foot_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    root_pos_w = asset.data.root_pos_w[:, :3]
    rel_pos_w = foot_pos_w - root_pos_w.unsqueeze(1)
    num_feet = rel_pos_w.shape[1]
    rear_ids = torch.as_tensor(rear_foot_indices, dtype=torch.long, device=rel_pos_w.device)
    if torch.any((rear_ids < 0) | (rear_ids >= num_feet)):
        raise ValueError(f"rear_foot_indices must index {num_feet} feet")

    root_quat_w = asset.data.root_quat_w.unsqueeze(1).expand(-1, num_feet, -1).reshape(-1, 4)
    rel_pos_b = math_utils.quat_apply_inverse(root_quat_w, rel_pos_w.reshape(-1, 3)).reshape(
        rel_pos_w.shape[0], num_feet, 3
    )
    rear_x = rel_pos_b[:, rear_ids, 0]
    x_excess = torch.clamp((rear_x - float(max_rear_foot_x)) / max(float(x_scale), 1.0e-6), min=0.0, max=1.0)

    contact = _foot_contact(env, sensor_cfg, contact_threshold).to(dtype=x_excess.dtype)[:, rear_ids]
    normalizer = torch.clamp(torch.sum(contact, dim=1), min=1.0)
    penalty = torch.sum(torch.square(x_excess) * contact, dim=1) / normalizer
    return active * penalty


def pitch_abs_l1(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize absolute base pitch angle."""
    asset = env.scene[asset_cfg.name]
    _, pitch, _ = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    return torch.abs(pitch)


def terrain_levels_vel_public_init_guard(
    env,
    env_ids,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Update terrain levels from safe translational progress.

    DreamWaQ/legged_gym computes the game-inspired terrain curriculum from reset-time
    root states that are already aligned with each environment origin. IsaacLab calls
    curriculum terms before reset events, so the first reset can see construction-time
    root states and incorrectly advance every environment by one level.

    A completed translational episode advances only after safely crossing half a terrain
    tile. Any non-timeout termination moves down. All other safe timeouts leave terrain
    difficulty unchanged, avoiding false downgrades when commands change mid-episode.
    """
    terrain = env.scene.terrain
    terrain_levels = getattr(terrain, "terrain_levels", None)

    def _mean_level_without_flat() -> torch.Tensor:
        if terrain_levels is None:
            return torch.zeros((), device=env.device)
        from gogo_learn.dreamwaq.training_diagnostics import fast_diagnostics_enabled, complex_terrain_mean
        if fast_diagnostics_enabled():
            return complex_terrain_mean(terrain)
        fallback = torch.mean(terrain_levels.float())
        terrain_types = getattr(terrain, "terrain_types", None)
        generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
        names = list(getattr(generator, "sub_terrains", {}).keys()) if generator is not None else []
        if terrain_types is None or not names or "flat" not in names:
            return fallback
        proportions = torch.tensor(
            [float(getattr(generator.sub_terrains[name], "proportion", 0.0)) for name in names],
            device=terrain_levels.device,
            dtype=torch.float32,
        )
        proportion_sum = proportions.sum()
        if float(proportion_sum) <= 0.0:
            return fallback
        num_cols = max(int(getattr(generator, "num_cols", 0)), 1)
        cumulative = torch.cumsum(proportions / proportion_sum, dim=0)
        columns = torch.arange(num_cols, device=terrain_levels.device, dtype=proportions.dtype) / num_cols + 0.001
        column_labels = torch.searchsorted(cumulative, columns, right=True).clamp(max=len(names) - 1)
        labels = column_labels[terrain_types.to(device=terrain_levels.device, dtype=torch.long).clamp(0, num_cols - 1)]
        nonflat = labels != names.index("flat")
        if bool(torch.any(nonflat)):
            return torch.mean(terrain_levels.float()[nonflat])
        return fallback

    if not getattr(env, "_gogo_public_like_terrain_curriculum_started", False):
        env._gogo_public_like_terrain_curriculum_started = True
        return _mean_level_without_flat()
    if getattr(terrain, "terrain_origins", None) is None:
        return torch.zeros((), device=env.device)

    terminated = getattr(env, "reset_terminated", None)
    timed_out = getattr(env, "reset_time_outs", None)
    # Explicit pre-step resets have no episode outcome; resume resets may retain stale flags.
    if terminated is None or timed_out is None:
        return _mean_level_without_flat()
    terminated = terminated[env_ids].to(torch.bool)
    timed_out = timed_out[env_ids].to(torch.bool)
    episode_lengths = getattr(env, "episode_length_buf", None)
    active_episode = (episode_lengths[env_ids] > 0) if episode_lengths is not None else torch.ones_like(terminated)

    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("base_velocity")
    distance = torch.norm(asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    command_speed = torch.norm(command[env_ids, :2], dim=1)
    translating = command_speed >= 0.05
    move_up = (
        active_episode
        & timed_out
        & ~terminated
        & translating
        & (distance > terrain.cfg.terrain_generator.size[0] / 2)
    )
    move_down = active_episode & terminated
    terrain.update_env_origins(env_ids, move_up, move_down)
    return _mean_level_without_flat()


def terrain_type_metrics(env, env_ids) -> dict[str, torch.Tensor | float]:
    """Return reset-time terrain-family level diagnostics for TensorBoard.

    TerrainImporter stores the terrain column index in ``terrain_types`` while
    TerrainGenerator stores the sub-terrain family proportions.  Reconstruct
    the same column-to-family mapping used by the terrain traversal command,
    then summarize the already-existing level/type tensors.  This term is
    intentionally read-only and runs once per curriculum reset.
    """
    del env_ids
    terrain = env.scene.terrain
    levels = getattr(terrain, "terrain_levels", None)
    terrain_types = getattr(terrain, "terrain_types", None)
    generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if levels is None or terrain_types is None or generator is None:
        return {}

    from gogo_learn.dreamwaq.training_diagnostics import fast_diagnostics_enabled, terrain_level_metrics
    if fast_diagnostics_enabled():
        return terrain_level_metrics(terrain)

    names = list(getattr(generator, "sub_terrains", {}).keys())
    if not names:
        return {}
    num_cols = max(int(getattr(generator, "num_cols", 0)), 1)
    proportions = torch.tensor(
        [float(getattr(generator.sub_terrains[name], "proportion", 0.0)) for name in names],
        device=levels.device,
        dtype=torch.float32,
    )
    proportion_sum = proportions.sum().clamp_min(torch.finfo(proportions.dtype).eps)
    cumulative = torch.cumsum(proportions / proportion_sum, dim=0)
    columns = torch.arange(num_cols, device=levels.device, dtype=proportions.dtype) / num_cols + 0.001
    column_labels = torch.searchsorted(cumulative, columns, right=True).clamp(max=len(names) - 1)
    labels = column_labels[terrain_types.to(device=levels.device, dtype=torch.long).clamp(0, num_cols - 1)]

    level_count = int(getattr(getattr(terrain, "terrain_origins", None), "shape", (1,))[0])
    level_count = max(level_count, 1)
    total_envs = max(int(levels.numel()), 1)
    result: dict[str, torch.Tensor] = {}
    level_values = levels.float()
    for index, name in enumerate(names):
        mask = labels == index
        count = mask.sum().to(dtype=level_values.dtype)
        denominator = count.clamp_min(1.0)
        result[f"{name}/mean_level"] = (level_values * mask).sum() / denominator
        result[f"{name}/env_fraction"] = count / total_envs
        for level in range(level_count):
            result[f"{name}/level_{level}_fraction"] = (
                ((levels == level) & mask).sum().to(dtype=level_values.dtype) / denominator
            )
    return result


def amp_style_ids_from_commands(commands: torch.Tensor) -> torch.Tensor:
    """Map velocity commands to the versioned omnidirectional MPC style ids."""
    if commands.ndim != 2 or commands.shape[1] < 3:
        raise ValueError(f"commands must have shape (N, >=3), got {tuple(commands.shape)}")
    x, y, yaw = commands[:, 0], commands[:, 1], commands[:, 2]
    planar = torch.linalg.norm(commands[:, :2], dim=1)
    style = torch.zeros(commands.shape[0], dtype=torch.long, device=commands.device)
    stand = torch.linalg.norm(commands[:, :3], dim=1) < 0.05
    straight = (torch.abs(y) < 0.08) & (torch.abs(yaw) < 0.15)
    style[stand] = 1
    style[(x >= 0.08) & (x < 0.40) & straight] = 2
    style[(x >= 0.40) & (x < 0.75) & straight] = 3
    style[(x >= 0.75) & straight] = 4
    style[(x <= -0.08) & straight] = 5
    style[(torch.abs(x) < 0.12) & (y >= 0.08) & (torch.abs(yaw) < 0.15)] = 6
    style[(torch.abs(x) < 0.12) & (y <= -0.08) & (torch.abs(yaw) < 0.15)] = 7
    style[(yaw >= 0.15) & (planar < 0.12)] = 8
    style[(yaw <= -0.15) & (planar < 0.12)] = 9
    mixed = (planar >= 0.12) & (
        (torch.abs(yaw) >= 0.15)
        | ((torch.abs(x) >= 0.12) & (torch.abs(y) >= 0.08))
    )
    style[mixed & ((y > 0.0) | (yaw > 0.0))] = 10
    style[mixed & ((y < 0.0) | (yaw < 0.0))] = 11
    return style


def amp_gate_from_style_and_terrain(style_ids: torch.Tensor, terrain_is_flat: torch.Tensor) -> torch.Tensor:
    """Enable AMP only for supported commands on explicit flat terrain tiles."""
    if style_ids.shape != terrain_is_flat.shape:
        raise ValueError(f"style and terrain masks must match, got {style_ids.shape} and {terrain_is_flat.shape}")
    return ((style_ids > 0) & terrain_is_flat.to(dtype=torch.bool)).to(dtype=torch.float32)


def amp_foot_pos_body(
    env,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return selected foot positions in the full root-body frame."""
    asset = env.scene[asset_cfg.name]
    foot_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids]
    root_pos_w = asset.data.root_pos_w[:, None, :]
    offsets_w = foot_pos_w - root_pos_w
    root_quat = asset.data.root_quat_w[:, None, :].expand(-1, offsets_w.shape[1], -1)
    offsets_b = math_utils.quat_rotate_inverse(root_quat.reshape(-1, 4), offsets_w.reshape(-1, 3))
    return offsets_b.reshape(offsets_w.shape[0], -1)


def amp_style_id(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Return one AMP style id per environment as a one-column tensor."""
    command = env.command_manager.get_command(command_name)
    return amp_style_ids_from_commands(command).unsqueeze(-1)


def amp_flat_terrain_mask(env) -> torch.Tensor:
    """Identify explicit flat generator columns; unknown terrain layouts are gated off."""
    terrain = env.scene.terrain
    if terrain.cfg.terrain_type == "plane":
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    terrain_types = getattr(terrain, "terrain_types", None)
    generator = getattr(terrain.cfg, "terrain_generator", None)
    if terrain_types is None or generator is None or "flat" not in generator.sub_terrains:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if not generator.curriculum:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    names = list(generator.sub_terrains)
    proportions = [float(generator.sub_terrains[name].proportion) for name in names]
    total = max(sum(proportions), 1.0e-12)
    cumulative = []
    running = 0.0
    for proportion in proportions:
        running += proportion / total
        cumulative.append(running)
    flat_index = names.index("flat")
    flat_columns = []
    for column in range(int(generator.num_cols)):
        choice = column / float(generator.num_cols) + 0.001
        type_index = next((index for index, upper in enumerate(cumulative) if choice < upper), len(cumulative) - 1)
        if type_index == flat_index:
            flat_columns.append(column)
    if not flat_columns:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    columns = torch.as_tensor(flat_columns, device=terrain_types.device, dtype=terrain_types.dtype)
    return torch.isin(terrain_types, columns)


def amp_style_gate(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Return a one-column AMP reward/replay gate."""
    style = amp_style_ids_from_commands(env.command_manager.get_command(command_name))
    return amp_gate_from_style_and_terrain(style, amp_flat_terrain_mask(env)).unsqueeze(-1)


def motor_power_percent(
    env,
    max_joint_power: float = 250.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return per-joint mechanical power usage normalized to a configured motor limit."""
    asset = env.scene[asset_cfg.name]
    joint_power = torch.abs(asset.data.applied_torque[:, asset_cfg.joint_ids] * asset.data.joint_vel[:, asset_cfg.joint_ids])
    return torch.clamp(joint_power / max_joint_power, 0.0, 1.0)


def joint_power_l1(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return summed absolute mechanical joint power."""
    asset = env.scene[asset_cfg.name]
    joint_power = torch.abs(asset.data.applied_torque[:, asset_cfg.joint_ids] * asset.data.joint_vel[:, asset_cfg.joint_ids])
    return torch.sum(joint_power, dim=1)


def power_distribution_variance(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize uneven motor power usage as in DreamWaQ."""
    asset = env.scene[asset_cfg.name]
    joint_power = torch.abs(asset.data.applied_torque[:, asset_cfg.joint_ids] * asset.data.joint_vel[:, asset_cfg.joint_ids])
    return torch.var(joint_power, dim=1, unbiased=False)


def computed_torque_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_limit: float = 1.0,
) -> torch.Tensor:
    """Penalize actuator torque demand before simulation effort clipping."""
    asset = env.scene[asset_cfg.name]
    torque = asset.data.computed_torque[:, asset_cfg.joint_ids]
    if normalize_by_limit > 0.0:
        torque = torque / normalize_by_limit
    return torch.mean(torch.square(torque), dim=1)


def computed_torque_limit_penalty(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    soft_limit: float = 0.42,
    hard_limit: float = 0.60,
    max_excess_ratio: float = 4.0,
    joint_weights: tuple[float, ...] | None = None,
) -> torch.Tensor:
    """Penalize torque demand above a soft limit before effort clipping hides it."""
    asset = env.scene[asset_cfg.name]
    torque = torch.abs(asset.data.computed_torque[:, asset_cfg.joint_ids])
    scale = max(float(hard_limit), 1e-6)
    excess = torch.clamp((torque - float(soft_limit)) / scale, min=0.0, max=float(max_excess_ratio))
    penalty = torch.square(excess)
    if joint_weights is not None:
        weights = torch.as_tensor(joint_weights, dtype=penalty.dtype, device=penalty.device)
        if weights.numel() != penalty.shape[1]:
            raise ValueError(f"joint_weights has {weights.numel()} values, expected {penalty.shape[1]}.")
        penalty = penalty * weights.unsqueeze(0)
    return torch.mean(penalty, dim=1)


def applied_torque_soft_limit_penalty(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    soft_limit: float = 0.48,
    hard_limit: float = 0.60,
    max_excess_ratio: float = 1.0,
    joint_weights: tuple[float, ...] | None = None,
) -> torch.Tensor:
    """Penalize actual clipped actuator torque as it approaches the hardware limit."""
    asset = env.scene[asset_cfg.name]
    torque = torch.abs(asset.data.applied_torque[:, asset_cfg.joint_ids])
    scale = max(float(hard_limit) - float(soft_limit), 1e-6)
    excess = torch.clamp((torque - float(soft_limit)) / scale, min=0.0, max=float(max_excess_ratio))
    penalty = torch.square(excess)
    if joint_weights is not None:
        weights = torch.as_tensor(joint_weights, dtype=penalty.dtype, device=penalty.device)
        if weights.numel() != penalty.shape[1]:
            raise ValueError(f"joint_weights has {weights.numel()} values, expected {penalty.shape[1]}.")
        penalty = penalty * weights.unsqueeze(0)
    return torch.mean(penalty, dim=1)


def applied_torque_near_limit_fraction(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.54,
) -> torch.Tensor:
    """Return the fraction of joints currently close to actuator saturation."""
    asset = env.scene[asset_cfg.name]
    torque = torch.abs(asset.data.applied_torque[:, asset_cfg.joint_ids])
    return torch.mean((torque >= float(threshold)).to(dtype=torch.float32), dim=1)


def applied_torque_saturation_termination(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.595,
    max_saturated_joints: int = 6,
    grace_time_s: float = 0.35,
) -> torch.Tensor:
    """Terminate when too many joints hit the actuator limit at the same instant."""
    asset = env.scene[asset_cfg.name]
    torque = torch.abs(asset.data.applied_torque[:, asset_cfg.joint_ids])
    saturated_joints = torch.sum(torque >= float(threshold), dim=1)
    past_grace = env.episode_length_buf.to(torch.float32) * env.step_dt > float(grace_time_s)
    return past_grace & (saturated_joints >= int(max_saturated_joints))


def applied_torque_any_saturation_termination(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.599,
    grace_time_s: float = 0.50,
) -> torch.Tensor:
    """Terminate when any joint reaches hard saturation after a short startup grace period."""
    asset = env.scene[asset_cfg.name]
    torque = torch.abs(asset.data.applied_torque[:, asset_cfg.joint_ids])
    past_grace = env.episode_length_buf.to(torch.float32) * env.step_dt > float(grace_time_s)
    return past_grace & torch.any(torque >= float(threshold), dim=1)


def paper_penalty_schedule_multiplier(
    env,
    half_life_iterations: float = 400.0,
    ppo_steps_per_iteration: int = 32,
) -> torch.Tensor:
    """Ramp new paper-style penalties to avoid an early stand-still solution."""
    device = torch.device(getattr(env, "device", "cpu"))
    num_envs = int(getattr(env, "num_envs", 1))
    if half_life_iterations <= 0.0 or ppo_steps_per_iteration <= 0:
        return torch.ones(num_envs, dtype=torch.float32, device=device)

    step_counter = torch.as_tensor(getattr(env, "common_step_counter", 0), dtype=torch.float32, device=device)
    iteration = step_counter / float(ppo_steps_per_iteration)
    half = torch.tensor(0.5, dtype=torch.float32, device=device)
    scale = 1.0 - torch.pow(half, iteration / float(half_life_iterations))
    return scale.reshape(1).expand(num_envs)


def paper_equivalent_energy_proxy(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    torque_limit: float = 33.5,
    velocity_limit: float = 21.0,
    torque_weight: float = 0.8,
    positive_power_weight: float = 0.2,
    clip_max: float = 2.0,
    half_life_iterations: float = 400.0,
    ppo_steps_per_iteration: int = 32,
) -> torch.Tensor:
    """Simplified A1 energy cost: normalized torque L2 plus positive mechanical power."""
    asset = env.scene[asset_cfg.name]
    torque = asset.data.applied_torque[:, asset_cfg.joint_ids]
    velocity = asset.data.joint_vel[:, asset_cfg.joint_ids]
    torque_norm = torque / max(float(torque_limit), 1.0e-6)
    velocity_norm = velocity / max(float(velocity_limit), 1.0e-6)
    torque_cost = torch.mean(torch.square(torque_norm), dim=1)
    positive_power_cost = torch.mean(torch.clamp(torque_norm * velocity_norm, min=0.0), dim=1)
    proxy = float(torque_weight) * torque_cost + float(positive_power_weight) * positive_power_cost
    if clip_max > 0.0:
        proxy = torch.clamp(proxy, min=0.0, max=float(clip_max))
    schedule = paper_penalty_schedule_multiplier(
        env,
        half_life_iterations=half_life_iterations,
        ppo_steps_per_iteration=ppo_steps_per_iteration,
    ).to(device=proxy.device, dtype=proxy.dtype)
    return proxy * schedule


def paper_joint_speed_soft_limit(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    soft_limit: float = 17.0,
    hard_limit: float = 21.0,
    max_excess_ratio: float = 1.0,
    half_life_iterations: float = 400.0,
    ppo_steps_per_iteration: int = 32,
) -> torch.Tensor:
    """Penalize only joint speeds close to the motor limit."""
    asset = env.scene[asset_cfg.name]
    velocity = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids])
    scale = max(float(hard_limit) - float(soft_limit), 1.0e-6)
    excess = torch.clamp((velocity - float(soft_limit)) / scale, min=0.0, max=float(max_excess_ratio))
    penalty = torch.mean(torch.square(excess), dim=1)
    schedule = paper_penalty_schedule_multiplier(
        env,
        half_life_iterations=half_life_iterations,
        ppo_steps_per_iteration=ppo_steps_per_iteration,
    ).to(device=penalty.device, dtype=penalty.dtype)
    return penalty * schedule


def paper_scheduled_foot_touchdown_velocity(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    history_length: int = 3,
    half_life_iterations: float = 400.0,
    ppo_steps_per_iteration: int = 32,
) -> torch.Tensor:
    """Penalize foot speed around first contact as a lightweight impact proxy."""
    asset = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    speed = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :], dim=-1)
    history_length = max(int(history_length), 1)
    if history_length > 1:
        attr_name = "_gogo_paper_ftd_speed_history"
        history = getattr(env, attr_name, None)
        expected_shape = (speed.shape[0], history_length, speed.shape[1])
        if history is None or tuple(history.shape) != expected_shape or history.device != speed.device:
            history = speed.unsqueeze(1).repeat(1, history_length, 1)
        else:
            history = torch.cat((history[:, 1:, :], speed.unsqueeze(1)), dim=1)
        setattr(env, attr_name, history.detach())
        speed = torch.max(history, dim=1).values

    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids].to(dtype=speed.dtype)
    schedule = paper_penalty_schedule_multiplier(
        env,
        half_life_iterations=half_life_iterations,
        ppo_steps_per_iteration=ppo_steps_per_iteration,
    ).to(device=speed.device, dtype=speed.dtype)
    return torch.sum(speed * first_contact, dim=1) * schedule


def non_foot_contact_count(
    env,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    history_length: int | None = None,
) -> torch.Tensor:
    """Count contacting bodies over the most recent contact-sensor frames.

    ``history_length=None`` preserves the existing full-history behavior. A
    smaller value is used by the terrain Go2-adaptive trial to avoid turning a
    previous stair-edge scrape into a persistent collision penalty.
    """
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    if history_length is not None:
        forces = forces[:, : max(int(history_length), 1), :, :]
    contacts = torch.linalg.vector_norm(forces, dim=-1).amax(dim=1) > float(threshold)
    return contacts.float().sum(dim=1)


def paper_collision_indicator(
    env,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Single collision penalty for joint-limit hits or non-foot body contact."""
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    joint_limits = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, :]
    joint_limit_hit = torch.any((joint_pos < joint_limits[..., 0]) | (joint_pos > joint_limits[..., 1]), dim=1)

    contact_sensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    body_contact = torch.max(torch.linalg.norm(net_contact_forces, dim=-1), dim=1)[0] > float(threshold)
    body_contact = torch.any(body_contact, dim=1)
    return (joint_limit_hit | body_contact).to(dtype=joint_pos.dtype)


def dreamwaq_foot_clearance_l2(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    desired_clearance: float = 0.08,
) -> torch.Tensor:
    """DreamWaQ Table-I foot-clearance penalty using terrain-relative foot height.

    This implements sum_k (p_des_f,z,k - p_f,z,k)^2 * ||v_f,xy,k||.
    The desired foot height is approximated as the nearest height-scan terrain
    sample plus a fixed clearance. This term is reward-only privileged
    information and does not change the proprioceptive actor observation.
    """
    asset = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_cfg.name]

    foot_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    foot_vel_w = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :]
    ray_hits_w = sensor.data.ray_hits_w

    foot_xy = foot_pos_w[..., :2]
    ray_xy = ray_hits_w[..., :2]
    nearest_ray_ids = torch.argmin(
        torch.sum(torch.square(foot_xy.unsqueeze(2) - ray_xy.unsqueeze(1)), dim=-1),
        dim=-1,
    )
    ray_z = ray_hits_w[..., 2].unsqueeze(1).expand(-1, foot_pos_w.shape[1], -1)
    terrain_z = torch.gather(ray_z, dim=2, index=nearest_ray_ids.unsqueeze(-1)).squeeze(-1)

    desired_foot_z = terrain_z + float(desired_clearance)
    foot_height_error = torch.square(desired_foot_z - foot_pos_w[..., 2])
    foot_speed_xy = torch.linalg.norm(foot_vel_w[..., :2], dim=-1)
    return torch.sum(foot_height_error * foot_speed_xy, dim=1)


def finite_base_height_l1(
    env,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("base_height_scanner"),
) -> torch.Tensor:
    """GO2 absolute height error using the shared finite local AMP height estimate."""

    sensor = env.scene[sensor_cfg.name]
    valid_height = torch.isfinite(sensor.data.ray_hits_w[..., 2]).any(dim=-1)
    measured_height = amp_base_height(env, asset_cfg=asset_cfg, sensor_cfg=sensor_cfg).squeeze(-1)
    penalty = torch.abs(measured_height - float(target_height))
    return torch.where(valid_height, penalty, torch.zeros_like(penalty))


def finite_base_height_l2(
    env,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("base_height_scanner"),
) -> torch.Tensor:
    """Penalize terrain-relative base height while ignoring invalid ray hits."""

    sensor = env.scene[sensor_cfg.name]
    terrain_heights = sensor.data.ray_hits_w[..., 2]
    valid_height = torch.isfinite(terrain_heights).any(dim=-1)
    measured_height = amp_base_height(env, asset_cfg=asset_cfg, sensor_cfg=sensor_cfg).squeeze(-1)
    height_error = measured_height - float(target_height)
    penalty = torch.square(height_error)
    return torch.where(valid_height, penalty, torch.zeros_like(penalty))


def amp_base_height(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
) -> torch.Tensor:
    """返回 AMP 状态使用的 terrain-relative base height（形状为 ``N x 1``）。

    参考 IsaacGym 的 `_get_base_heights()` 用局部地形采样估计机身离地高度。
    IsaacLab 射线未命中时会产生 ``inf``，这里仅对有限命中点求均值；整行都
    无效时退回 root 高度，保证不会把无效传感器值送入 PPO/CENet。
    """
    asset = env.scene[asset_cfg.name]
    root_z = asset.data.root_pos_w[:, 2]
    try:
        sensor = env.scene[sensor_cfg.name]
        ray_z = sensor.data.ray_hits_w[..., 2]
    except (KeyError, AttributeError):
        return root_z.unsqueeze(-1)

    finite_mask = torch.isfinite(ray_z)
    finite_count = finite_mask.sum(dim=-1)
    terrain_sum = torch.where(finite_mask, ray_z, torch.zeros_like(ray_z)).sum(dim=-1)
    terrain_mean = terrain_sum / finite_count.clamp_min(1)
    result = torch.where(finite_count > 0, root_z - terrain_mean, root_z)
    return result.unsqueeze(-1)


def action_smoothness_l2(env) -> torch.Tensor:
    """Second-order action smoothness penalty."""
    current_action = env.action_manager.action
    previous_action = getattr(env.action_manager, "prev_action", None)
    if previous_action is None:
        return torch.zeros(current_action.shape[0], device=current_action.device)
    previous_previous_action = getattr(env, "_gogo_prev_prev_action", None)
    if previous_previous_action is None or previous_previous_action.shape != current_action.shape:
        previous_previous_action = previous_action
    else:
        # ActionManager clears prev_action per environment on reset.  Do not
        # carry the prior episode into the second-order difference.
        reset_envs = previous_action.abs().sum(dim=1) <= 1.0e-8
        previous_previous_action = torch.where(reset_envs.unsqueeze(1), previous_action, previous_previous_action)
    value = torch.sum(torch.square(current_action - 2.0 * previous_action + previous_previous_action), dim=1)
    env._gogo_prev_prev_action = previous_action.detach().clone()
    return value


def action_rate_soft_limit_penalty(
    env,
    soft_limit: float = 0.35,
    hard_limit: float = 1.60,
    max_excess_ratio: float = 1.0,
    reduction: str = "mean",
    half_life_iterations: float = 120.0,
    ppo_steps_per_iteration: int = 32,
) -> torch.Tensor:
    """Penalize single-step action jumps only after they exceed a soft threshold."""
    current_action = env.action_manager.action
    previous_action = getattr(env.action_manager, "prev_action", None)
    if previous_action is None:
        return torch.zeros(current_action.shape[0], device=current_action.device, dtype=current_action.dtype)

    scale = max(float(hard_limit) - float(soft_limit), 1.0e-6)
    action_delta = torch.abs(current_action - previous_action)
    excess = torch.clamp((action_delta - float(soft_limit)) / scale, min=0.0, max=float(max_excess_ratio))
    squared_excess = torch.square(excess)
    if reduction == "sum":
        penalty = torch.sum(squared_excess, dim=1)
    elif reduction == "mean":
        penalty = torch.mean(squared_excess, dim=1)
    else:
        raise ValueError(f"Unsupported action_rate_soft_limit_penalty reduction: {reduction!r}")

    schedule = paper_penalty_schedule_multiplier(
        env,
        half_life_iterations=half_life_iterations,
        ppo_steps_per_iteration=ppo_steps_per_iteration,
    ).to(device=penalty.device, dtype=penalty.dtype)
    return penalty * schedule


def base_lin_acc(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Root linear acceleration expressed in the root frame."""
    asset = env.scene[asset_cfg.name]
    root_acc_w = asset.data.body_lin_acc_w[:, 0, :]
    return math_utils.quat_apply_inverse(asset.data.root_quat_w, root_acc_w)


def last_action_with_reset_seed(env) -> torch.Tensor:
    """Return recorded handoff action on the first reset step, then normal last actions."""
    action = env.action_manager.action
    seed = getattr(env, "_gogo_reset_last_action", None)
    use_seed = getattr(env, "_gogo_use_reset_last_action", None)
    if seed is None or use_seed is None:
        return action
    first_step = env.episode_length_buf == 0
    use_recorded_action = use_seed & first_step
    return torch.where(use_recorded_action.unsqueeze(1), seed, action)


def reset_stair_climb_root_state(
    env,
    env_ids: torch.Tensor,
    first_riser_x: float,
    step_height_range: tuple[float, float],
    approach_probability: float = 0.65,
    approach_x_range: tuple[float, float] = (-0.20, 0.18),
    near_step_x_range: tuple[float, float] = (0.58, 0.88),
    y_range: tuple[float, float] = (-0.06, 0.06),
    yaw_range: tuple[float, float] = (-0.08, 0.08),
    base_height: float = 0.31,
    step_base_clearance: float = 0.29,
    velocity_range: dict[str, tuple[float, float]] | None = None,
    joint_position_scale_range: tuple[float, float] = (0.98, 1.02),
    joint_velocity_range: tuple[float, float] = (-0.05, 0.05),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset root either on the approach or near the first step for staged stair learning."""
    asset = env.scene[asset_cfg.name]
    root_states = asset.data.default_root_state[env_ids].clone()
    num_envs = len(env_ids)
    device = asset.device

    stage_sample = torch.rand(num_envs, device=device)
    use_approach = stage_sample < approach_probability
    approach_x = math_utils.sample_uniform(
        approach_x_range[0], approach_x_range[1], (num_envs,), device=device
    )
    near_step_x = math_utils.sample_uniform(
        near_step_x_range[0], near_step_x_range[1], (num_envs,), device=device
    )
    local_x = torch.where(use_approach, approach_x, near_step_x)
    local_y = math_utils.sample_uniform(y_range[0], y_range[1], (num_envs,), device=device)
    local_z = torch.where(
        use_approach,
        torch.full((num_envs,), base_height, device=device),
        _terrain_level_step_height(env, step_height_range)[env_ids] + step_base_clearance,
    )
    positions = env.scene.env_origins[env_ids] + torch.stack((local_x, local_y, local_z), dim=-1)

    yaw = math_utils.sample_uniform(yaw_range[0], yaw_range[1], (num_envs,), device=device)
    zeros = torch.zeros_like(yaw)
    orientations = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)

    if velocity_range is None:
        velocity_range = {}
    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=device)
    velocities = root_states[:, 7:13] + math_utils.sample_uniform(
        ranges[:, 0], ranges[:, 1], (num_envs, 6), device=device
    )

    asset.write_root_pose_to_sim(torch.cat((positions, orientations), dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)

    joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = asset.data.default_joint_vel[env_ids].clone()
    joint_pos *= math_utils.sample_uniform(
        joint_position_scale_range[0], joint_position_scale_range[1], joint_pos.shape, device=device
    )
    joint_vel += math_utils.sample_uniform(
        joint_velocity_range[0], joint_velocity_range[1], joint_vel.shape, device=device
    )
    joint_pos_limits = asset.data.soft_joint_pos_limits[env_ids]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])
    joint_vel_limits = asset.data.soft_joint_vel_limits[env_ids]
    joint_vel = joint_vel.clamp_(-joint_vel_limits, joint_vel_limits)
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    _set_reset_last_action_seed(env, env_ids, None)


_SWITCH_STATE_CACHE: dict[str, dict[str, torch.Tensor]] = {}


def _set_reset_last_action_seed(env, env_ids: torch.Tensor, last_action: torch.Tensor | None) -> None:
    action_dim = env.action_manager.total_action_dim
    if not hasattr(env, "_gogo_reset_last_action"):
        env._gogo_reset_last_action = torch.zeros((env.num_envs, action_dim), dtype=torch.float32, device=env.device)
        env._gogo_use_reset_last_action = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    if last_action is None:
        env._gogo_reset_last_action[env_ids] = 0.0
        env._gogo_use_reset_last_action[env_ids] = False
        return

    if last_action.shape[-1] != action_dim:
        raise ValueError(f"Recorded last_action has dim {last_action.shape[-1]}, expected {action_dim}.")
    env._gogo_reset_last_action[env_ids] = last_action.to(device=env.device, dtype=torch.float32)
    env._gogo_use_reset_last_action[env_ids] = True


def reset_stair_climb_from_switch_state_dataset(
    env,
    env_ids: torch.Tensor,
    dataset_path: str,
    x_jitter: tuple[float, float] = (-0.03, 0.03),
    y_jitter: tuple[float, float] = (-0.03, 0.03),
    yaw_jitter: tuple[float, float] = (-0.06, 0.06),
    velocity_scale_range: tuple[float, float] = (0.85, 1.15),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset the robot to recorded approach states so finisher training sees real switch conditions."""
    asset = env.scene[asset_cfg.name]
    dataset = _load_switch_state_dataset(dataset_path, device=asset.device)
    num_envs = len(env_ids)
    sample_ids = torch.randint(dataset["root_pos_local"].shape[0], (num_envs,), device=asset.device)

    root_pos_local = dataset["root_pos_local"][sample_ids].clone()
    root_pos_local[:, 0] += math_utils.sample_uniform(x_jitter[0], x_jitter[1], (num_envs,), device=asset.device)
    root_pos_local[:, 1] += math_utils.sample_uniform(y_jitter[0], y_jitter[1], (num_envs,), device=asset.device)

    yaw_delta = math_utils.sample_uniform(yaw_jitter[0], yaw_jitter[1], (num_envs,), device=asset.device)
    zeros = torch.zeros_like(yaw_delta)
    yaw_offset = math_utils.quat_from_euler_xyz(zeros, zeros, yaw_delta)
    root_quat = math_utils.quat_mul(yaw_offset, dataset["root_quat_w"][sample_ids])

    root_vel = dataset["root_vel_w"][sample_ids].clone()
    velocity_scale = math_utils.sample_uniform(
        velocity_scale_range[0], velocity_scale_range[1], (num_envs, 1), device=asset.device
    )
    root_vel *= velocity_scale

    root_pos = env.scene.env_origins[env_ids] + root_pos_local
    asset.write_root_pose_to_sim(torch.cat((root_pos, root_quat), dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(root_vel, env_ids=env_ids)
    asset.write_joint_state_to_sim(
        dataset["joint_pos"][sample_ids],
        dataset["joint_vel"][sample_ids],
        env_ids=env_ids,
    )
    recorded_last_action = dataset.get("last_action", None)
    _set_reset_last_action_seed(
        env,
        env_ids,
        None if recorded_last_action is None else recorded_last_action[sample_ids],
    )


def reset_stair_climb_mixed_switch_and_near_step(
    env,
    env_ids: torch.Tensor,
    dataset_path: str,
    switch_probability: float,
    first_riser_x: float,
    step_height_range: tuple[float, float],
    near_step_x_range: tuple[float, float] = (0.70, 0.90),
    y_range: tuple[float, float] = (-0.06, 0.06),
    yaw_range: tuple[float, float] = (-0.08, 0.08),
    step_base_clearance: float = 0.29,
    x_jitter: tuple[float, float] = (-0.03, 0.03),
    y_jitter: tuple[float, float] = (-0.03, 0.03),
    yaw_jitter: tuple[float, float] = (-0.06, 0.06),
    velocity_scale_range: tuple[float, float] = (0.85, 1.15),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset from a mix of real switch states and the easier near-step finisher distribution."""
    asset = env.scene[asset_cfg.name]
    num_envs = len(env_ids)
    device = asset.device
    use_switch = torch.rand(num_envs, device=device) < switch_probability

    if use_switch.any():
        switch_env_ids = env_ids[use_switch]
        reset_stair_climb_from_switch_state_dataset(
            env,
            switch_env_ids,
            dataset_path=dataset_path,
            x_jitter=x_jitter,
            y_jitter=y_jitter,
            yaw_jitter=yaw_jitter,
            velocity_scale_range=velocity_scale_range,
            asset_cfg=asset_cfg,
        )

    if (~use_switch).any():
        near_env_ids = env_ids[~use_switch]
        root_states = asset.data.default_root_state[near_env_ids].clone()
        near_count = len(near_env_ids)
        local_x = math_utils.sample_uniform(near_step_x_range[0], near_step_x_range[1], (near_count,), device=device)
        local_y = math_utils.sample_uniform(y_range[0], y_range[1], (near_count,), device=device)
        local_z = _terrain_level_step_height(env, step_height_range)[near_env_ids] + step_base_clearance
        positions = env.scene.env_origins[near_env_ids] + torch.stack((local_x, local_y, local_z), dim=-1)
        yaw = math_utils.sample_uniform(yaw_range[0], yaw_range[1], (near_count,), device=device)
        zeros = torch.zeros_like(yaw)
        orientations = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)
        velocities = torch.zeros_like(root_states[:, 7:13])
        asset.write_root_pose_to_sim(torch.cat((positions, orientations), dim=-1), env_ids=near_env_ids)
        asset.write_root_velocity_to_sim(velocities, env_ids=near_env_ids)
        _set_reset_last_action_seed(env, near_env_ids, None)


def reset_stair_climb_mixed_approach_switch_and_near_step(
    env,
    env_ids: torch.Tensor,
    dataset_path: str,
    approach_probability: float,
    switch_probability: float,
    first_riser_x: float,
    step_height_range: tuple[float, float],
    approach_x_range: tuple[float, float] = (-0.20, 0.18),
    near_step_x_range: tuple[float, float] = (0.70, 0.90),
    y_range: tuple[float, float] = (-0.06, 0.06),
    yaw_range: tuple[float, float] = (-0.08, 0.08),
    base_height: float = 0.31,
    step_base_clearance: float = 0.29,
    x_jitter: tuple[float, float] = (-0.03, 0.03),
    y_jitter: tuple[float, float] = (-0.03, 0.03),
    yaw_jitter: tuple[float, float] = (-0.06, 0.06),
    velocity_scale_range: tuple[float, float] = (0.85, 1.15),
    approach_velocity_range: dict[str, tuple[float, float]] | None = None,
    near_velocity_range: dict[str, tuple[float, float]] | None = None,
    joint_position_scale_range: tuple[float, float] = (0.98, 1.02),
    joint_velocity_range: tuple[float, float] = (-0.05, 0.05),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset from approach starts, recorded handoff states, and near-step finisher states."""
    if approach_probability < 0.0 or switch_probability < 0.0 or approach_probability + switch_probability > 1.0:
        raise ValueError("approach_probability and switch_probability must be non-negative and sum to <= 1.")

    asset = env.scene[asset_cfg.name]
    num_envs = len(env_ids)
    device = asset.device
    stage_sample = torch.rand(num_envs, device=device)
    use_approach = stage_sample < approach_probability
    use_switch = (stage_sample >= approach_probability) & (
        stage_sample < approach_probability + switch_probability
    )
    use_near = ~(use_approach | use_switch)

    if use_approach.any():
        reset_stair_climb_root_state(
            env,
            env_ids[use_approach],
            first_riser_x=first_riser_x,
            step_height_range=step_height_range,
            approach_probability=1.0,
            approach_x_range=approach_x_range,
            near_step_x_range=near_step_x_range,
            y_range=y_range,
            yaw_range=yaw_range,
            base_height=base_height,
            step_base_clearance=step_base_clearance,
            velocity_range=approach_velocity_range,
            joint_position_scale_range=joint_position_scale_range,
            joint_velocity_range=joint_velocity_range,
            asset_cfg=asset_cfg,
        )

    if use_switch.any():
        reset_stair_climb_from_switch_state_dataset(
            env,
            env_ids[use_switch],
            dataset_path=dataset_path,
            x_jitter=x_jitter,
            y_jitter=y_jitter,
            yaw_jitter=yaw_jitter,
            velocity_scale_range=velocity_scale_range,
            asset_cfg=asset_cfg,
        )

    if use_near.any():
        reset_stair_climb_root_state(
            env,
            env_ids[use_near],
            first_riser_x=first_riser_x,
            step_height_range=step_height_range,
            approach_probability=0.0,
            approach_x_range=approach_x_range,
            near_step_x_range=near_step_x_range,
            y_range=y_range,
            yaw_range=yaw_range,
            base_height=base_height,
            step_base_clearance=step_base_clearance,
            velocity_range=near_velocity_range,
            joint_position_scale_range=joint_position_scale_range,
            joint_velocity_range=joint_velocity_range,
            asset_cfg=asset_cfg,
        )


def reset_random_terrain_level_then_stair_climb_mixed_approach(
    env,
    env_ids: torch.Tensor,
    dataset_path: str,
    approach_probability: float,
    switch_probability: float,
    first_riser_x: float,
    step_height_range: tuple[float, float],
    min_level: int = 0,
    max_level: int = 2,
    approach_x_range: tuple[float, float] = (-0.20, 0.18),
    near_step_x_range: tuple[float, float] = (0.70, 0.90),
    y_range: tuple[float, float] = (-0.06, 0.06),
    yaw_range: tuple[float, float] = (-0.08, 0.08),
    base_height: float = 0.31,
    step_base_clearance: float = 0.29,
    x_jitter: tuple[float, float] = (-0.03, 0.03),
    y_jitter: tuple[float, float] = (-0.03, 0.03),
    yaw_jitter: tuple[float, float] = (-0.06, 0.06),
    velocity_scale_range: tuple[float, float] = (0.85, 1.15),
    approach_velocity_range: dict[str, tuple[float, float]] | None = None,
    near_velocity_range: dict[str, tuple[float, float]] | None = None,
    joint_position_scale_range: tuple[float, float] = (0.98, 1.02),
    joint_velocity_range: tuple[float, float] = (-0.05, 0.05),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Randomize terrain rows before applying the staged stair reset."""
    terrain = env.scene.terrain
    levels = getattr(terrain, "terrain_levels", None)
    origins = getattr(terrain, "terrain_origins", None)
    types = getattr(terrain, "terrain_types", None)
    if levels is not None and origins is not None and types is not None:
        max_valid = int(origins.shape[0]) - 1
        lo = max(0, min(int(min_level), max_valid))
        hi = max(lo, min(int(max_level), max_valid))
        sampled_levels = torch.randint(lo, hi + 1, (len(env_ids),), device=env.device, dtype=levels.dtype)
        levels[env_ids] = sampled_levels
        terrain.env_origins[env_ids] = origins[levels[env_ids], types[env_ids]]

    reset_stair_climb_mixed_approach_switch_and_near_step(
        env,
        env_ids,
        dataset_path=dataset_path,
        approach_probability=approach_probability,
        switch_probability=switch_probability,
        first_riser_x=first_riser_x,
        step_height_range=step_height_range,
        approach_x_range=approach_x_range,
        near_step_x_range=near_step_x_range,
        y_range=y_range,
        yaw_range=yaw_range,
        base_height=base_height,
        step_base_clearance=step_base_clearance,
        x_jitter=x_jitter,
        y_jitter=y_jitter,
        yaw_jitter=yaw_jitter,
        velocity_scale_range=velocity_scale_range,
        approach_velocity_range=approach_velocity_range,
        near_velocity_range=near_velocity_range,
        joint_position_scale_range=joint_position_scale_range,
        joint_velocity_range=joint_velocity_range,
        asset_cfg=asset_cfg,
    )


def _load_switch_state_dataset(dataset_path: str, device: str) -> dict[str, torch.Tensor]:
    path = str(Path(dataset_path).expanduser().resolve())
    cached = _SWITCH_STATE_CACHE.get(path)
    if cached is None or next(iter(cached.values())).device != torch.device(device):
        loaded = torch.load(path, weights_only=False, map_location=device)
        cached = {key: value.to(device) for key, value in loaded.items() if isinstance(value, torch.Tensor)}
        _SWITCH_STATE_CACHE[path] = cached
    return cached


def stair_goal_state(
    env,
    target_x: float,
    target_z: float,
    step_height_range: tuple[float, float] | None = None,
    num_steps: int = 3,
    base_clearance: float = 0.30,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Privileged critic observation: remaining forward distance and relative base height."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    remaining_x = (target_x - root_pos[:, 0]).unsqueeze(1)
    height = root_pos[:, 2].unsqueeze(1)
    if step_height_range is None:
        target_height = torch.full_like(height, target_z)
    else:
        target_height = (float(num_steps) * _terrain_level_step_height(env, step_height_range) + base_clearance).unsqueeze(1)
    return torch.cat((remaining_x, height, target_height), dim=1)


def stair_handoff_state(
    env,
    target_x: float,
    x_scale: float = 1.0,
    y_scale: float = 0.5,
    yaw_scale: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Policy observation for the approach controller: remaining x, lateral offset, and yaw error."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    remaining_x = torch.clamp((target_x - root_pos[:, 0]) / x_scale, min=-0.35, max=1.20)
    lateral_y = torch.clamp(root_pos[:, 1] / y_scale, min=-1.0, max=1.0)
    yaw_error = torch.clamp(yaw / yaw_scale, min=-1.0, max=1.0)
    return torch.stack((remaining_x, lateral_y, yaw_error), dim=1)


def _terrain_level_step_height(env, step_height_range: tuple[float, float]) -> torch.Tensor:
    """Approximate the per-env stair height from the terrain curriculum level."""
    min_height, max_height = step_height_range
    terrain = env.scene.terrain
    levels = getattr(terrain, "terrain_levels", None)
    origins = getattr(terrain, "terrain_origins", None)
    if levels is None or origins is None:
        return torch.full((env.num_envs,), min_height, dtype=torch.float32, device=env.device)

    num_rows = max(int(origins.shape[0]), 1)
    difficulty = torch.clamp(levels.to(torch.float32) / float(num_rows), min=0.0, max=1.0)
    return min_height + difficulty * (max_height - min_height)


def stair_forward_progress_reward(
    env,
    target_x: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward normalized forward progress toward the top platform."""
    asset = env.scene[asset_cfg.name]
    root_x = asset.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    return torch.clamp(root_x / target_x, min=0.0, max=1.0)


def stair_forward_velocity_reward(
    env,
    target_x: float,
    max_speed: float = 0.8,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward forward velocity until the robot reaches the top platform."""
    asset = env.scene[asset_cfg.name]
    root_x = asset.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    active = (root_x < target_x).to(torch.float32)
    forward_speed = torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0, max=max_speed) / max_speed
    return active * forward_speed


def forward_velocity_reward(
    env,
    command_name: str = "base_velocity",
    min_command_x: float = 0.05,
    max_speed: float = 0.8,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward forward body velocity when the command asks for forward motion."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    commanded = (command[:, 0] > min_command_x).to(torch.float32)
    forward_speed = torch.clamp(asset.data.root_lin_vel_b[:, 0], min=0.0, max=max_speed) / max_speed
    return commanded * forward_speed


def commanded_stuck_penalty(
    env,
    command_name: str = "base_velocity",
    min_command_x: float = 0.12,
    min_speed_x: float = 0.04,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize standing still when a forward command is active."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    commanded = command[:, 0] > min_command_x
    slow = asset.data.root_lin_vel_b[:, 0] < min_speed_x
    return (commanded & slow).to(torch.float32)


def commanded_planar_velocity_reward(
    env,
    command_name: str = "base_velocity",
    min_command_norm: float = 0.05,
    max_speed: float = 0.55,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward body XY velocity along the commanded planar direction."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    command_xy = command[:, :2]
    command_norm = torch.linalg.norm(command_xy, dim=1)
    direction = command_xy / torch.clamp(command_norm.unsqueeze(1), min=1.0e-6)
    speed_along_command = torch.sum(asset.data.root_lin_vel_b[:, :2] * direction, dim=1)
    active = (command_norm > min_command_norm).to(torch.float32)
    return active * torch.clamp(speed_along_command, min=0.0, max=max_speed) / max_speed


def commanded_yaw_velocity_reward(
    env,
    command_name: str = "base_velocity",
    min_command_abs: float = 0.08,
    max_yaw_rate: float = 0.75,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward yaw velocity in the commanded yaw direction."""
    asset = env.scene[asset_cfg.name]
    yaw_command = env.command_manager.get_command(command_name)[:, 2]
    yaw_rate_along_command = asset.data.root_ang_vel_b[:, 2] * torch.sign(yaw_command)
    active = (torch.abs(yaw_command) > min_command_abs).to(torch.float32)
    return active * torch.clamp(yaw_rate_along_command, min=0.0, max=max_yaw_rate) / max_yaw_rate


def pure_yaw_swing_clearance_reward(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    max_planar_command_norm: float = 0.05,
    min_yaw_command_abs: float = 0.08,
    foot_radius: float = 0.012,
    clearance: float = 0.035,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Dense swing-foot clearance reward for pure-yaw commands."""
    command = env.command_manager.get_command(command_name)
    active = (
        (torch.linalg.norm(command[:, :2], dim=1) <= max_planar_command_norm)
        & (torch.abs(command[:, 2]) >= min_yaw_command_abs)
    ).to(torch.float32)
    quality = _phase_swing_clearance_quality(
        env, asset_cfg, command_name, foot_radius, clearance, f_min, f_max, gain, phase_offsets, gate_sharpness
    )
    return active * quality


def _phase_swing_clearance_quality(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    foot_radius: float,
    clearance: float,
    f_min: float,
    f_max: float,
    gain: float,
    phase_offsets: tuple[float, ...],
    gate_sharpness: float,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    swing_gate, _ = _trot_swing_stance_gates(env, command_name, f_min, f_max, gain, phase_offsets, gate_sharpness)
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_clearance = torch.clamp(foot_z - foot_radius, min=0.0)
    clearance_score = torch.clamp(foot_clearance / max(clearance, 1.0e-6), min=0.0, max=1.0)
    normalizer = torch.clamp(torch.sum(swing_gate, dim=1), min=1.0)
    return torch.sum(swing_gate * clearance_score, dim=1) / normalizer


def _low_foot_slide_score(
    env,
    asset_cfg: SceneEntityCfg,
    foot_radius: float,
    clearance: float,
    velocity_scale: float,
    foot_weights: tuple[float, ...] | None = None,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    foot_clearance = torch.clamp(foot_z - foot_radius, min=0.0)
    low_height = torch.clamp((clearance - foot_clearance) / max(clearance, 1.0e-6), min=0.0, max=1.0)
    foot_planar_vel = torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    moving = torch.tanh(velocity_scale * foot_planar_vel)
    slide = low_height * moving
    if foot_weights is None:
        return torch.mean(slide, dim=1)
    weights = torch.tensor(foot_weights, dtype=slide.dtype, device=slide.device)
    if weights.numel() != slide.shape[1]:
        raise ValueError(f"foot_weights has {weights.numel()} values, expected {slide.shape[1]}.")
    weights = weights / torch.clamp(torch.mean(weights), min=1.0e-6)
    return torch.mean(slide * weights.unsqueeze(0), dim=1)


def gait_gated_commanded_planar_velocity_reward(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    min_command_norm: float = 0.05,
    max_speed: float = 0.55,
    foot_radius: float = 0.012,
    clearance: float = 0.024,
    min_gate: float = 0.05,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Reward commanded planar speed only when phase-swing feet have useful clearance."""
    velocity_score = commanded_planar_velocity_reward(
        env,
        command_name=command_name,
        min_command_norm=min_command_norm,
        max_speed=max_speed,
    )
    clearance_quality = _phase_swing_clearance_quality(
        env, asset_cfg, command_name, foot_radius, clearance, f_min, f_max, gain, phase_offsets, gate_sharpness
    )
    gate = min_gate + (1.0 - min_gate) * clearance_quality
    return velocity_score * gate


def gait_gated_commanded_yaw_velocity_reward(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    min_command_abs: float = 0.08,
    max_yaw_rate: float = 0.75,
    foot_radius: float = 0.012,
    clearance: float = 0.024,
    min_gate: float = 0.05,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
) -> torch.Tensor:
    """Reward commanded yaw speed only when phase-swing feet are not skimming the floor."""
    velocity_score = commanded_yaw_velocity_reward(
        env,
        command_name=command_name,
        min_command_abs=min_command_abs,
        max_yaw_rate=max_yaw_rate,
    )
    clearance_quality = _phase_swing_clearance_quality(
        env, asset_cfg, command_name, foot_radius, clearance, f_min, f_max, gain, phase_offsets, gate_sharpness
    )
    gate = min_gate + (1.0 - min_gate) * clearance_quality
    return velocity_score * gate


def low_clearance_velocity_progress_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    min_planar_command_norm: float = 0.05,
    max_speed: float = 0.55,
    min_yaw_command_abs: float = 0.08,
    max_yaw_rate: float = 0.75,
    foot_radius: float = 0.012,
    clearance: float = 0.026,
    velocity_scale: float = 8.0,
    f_min: float = TROT_F_MIN,
    f_max: float = TROT_F_MAX,
    gain: float = TROT_F_GAIN,
    phase_offsets: tuple[float, ...] = TROT_FOOT_PHASE_OFFSETS,
    gate_sharpness: float = TROT_GATE_SHARPNESS,
    foot_weights: tuple[float, ...] | None = None,
) -> torch.Tensor:
    """Penalize making commanded progress by sliding feet close to the ground."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)

    command_xy = command[:, :2]
    command_norm = torch.linalg.norm(command_xy, dim=1)
    direction = command_xy / torch.clamp(command_norm.unsqueeze(1), min=1.0e-6)
    planar_speed_along_command = torch.sum(asset.data.root_lin_vel_b[:, :2] * direction, dim=1)
    planar_score = torch.clamp(planar_speed_along_command, min=0.0, max=max_speed) / max_speed
    planar_active = command_norm > min_planar_command_norm

    yaw_command = command[:, 2]
    yaw_rate_along_command = asset.data.root_ang_vel_b[:, 2] * torch.sign(yaw_command)
    yaw_score = torch.clamp(yaw_rate_along_command, min=0.0, max=max_yaw_rate) / max_yaw_rate
    yaw_active = torch.abs(yaw_command) > min_yaw_command_abs

    clearance_quality = _phase_swing_clearance_quality(
        env, asset_cfg, command_name, foot_radius, clearance, f_min, f_max, gain, phase_offsets, gate_sharpness
    )
    slide_score = _low_foot_slide_score(env, asset_cfg, foot_radius, clearance, velocity_scale, foot_weights)
    progress_score = torch.maximum(
        torch.where(planar_active, planar_score, torch.zeros_like(planar_score)),
        torch.where(yaw_active, yaw_score, torch.zeros_like(yaw_score)),
    )
    active = (planar_active | yaw_active).to(torch.float32)
    return active * progress_score * torch.clamp(1.0 - clearance_quality, min=0.0, max=1.0) * (0.5 + slide_score)


def commanded_velocity_stuck_penalty(
    env,
    command_name: str = "base_velocity",
    min_planar_command_norm: float = 0.08,
    min_planar_speed: float = 0.035,
    min_yaw_command_abs: float = 0.14,
    min_yaw_rate: float = 0.07,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize staying nearly still when planar or yaw velocity is commanded."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)

    command_xy = command[:, :2]
    command_norm = torch.linalg.norm(command_xy, dim=1)
    direction = command_xy / torch.clamp(command_norm.unsqueeze(1), min=1.0e-6)
    planar_speed_along_command = torch.sum(asset.data.root_lin_vel_b[:, :2] * direction, dim=1)
    planar_stuck = (command_norm > min_planar_command_norm) & (planar_speed_along_command < min_planar_speed)

    yaw_command = command[:, 2]
    yaw_rate_along_command = asset.data.root_ang_vel_b[:, 2] * torch.sign(yaw_command)
    yaw_stuck = (torch.abs(yaw_command) > min_yaw_command_abs) & (yaw_rate_along_command < min_yaw_rate)

    return (planar_stuck | yaw_stuck).to(torch.float32)


def commanded_planar_speed_overshoot_penalty(
    env,
    command_name: str = "base_velocity",
    low_command_speed: float = 0.85,
    min_actual_speed: float = 0.45,
    margin: float = 0.12,
    max_excess: float = 1.40,
    half_life_iterations: float = 120.0,
    ppo_steps_per_iteration: int = 32,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize carrying too much planar speed after the command has dropped."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    command_speed = torch.linalg.norm(command[:, :2], dim=1)
    actual_speed = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)

    low_command = command_speed <= float(low_command_speed)
    still_fast = actual_speed >= float(min_actual_speed)
    excess = torch.clamp(
        (actual_speed - command_speed - float(margin)) / max(float(max_excess), 1.0e-6),
        min=0.0,
        max=1.0,
    )
    penalty = (low_command & still_fast).to(dtype=actual_speed.dtype) * torch.square(excess)
    schedule = paper_penalty_schedule_multiplier(
        env,
        half_life_iterations=half_life_iterations,
        ppo_steps_per_iteration=ppo_steps_per_iteration,
    ).to(device=penalty.device, dtype=penalty.dtype)
    return penalty * schedule


def commanded_forward_velocity_reward(
    env,
    command_name: str = "base_velocity",
    min_command_x: float = 0.05,
    max_speed: float = 0.75,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward forward speed directly when the command asks for forward motion."""
    asset = env.scene[asset_cfg.name]
    command_x = env.command_manager.get_command(command_name)[:, 0]
    active = (command_x > min_command_x).to(torch.float32)
    speed_score = torch.clamp(asset.data.root_lin_vel_b[:, 0], min=0.0, max=max_speed) / max_speed
    command_scale = torch.clamp(command_x / max(max_speed, 1.0e-6), min=0.0, max=1.0)
    return active * speed_score * (0.35 + 0.65 * command_scale)


def commanded_backward_velocity_reward(
    env,
    command_name: str = "base_velocity",
    min_command_x: float = 0.05,
    max_speed: float = 0.75,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward backward body velocity when the command asks for reverse motion."""
    asset = env.scene[asset_cfg.name]
    command_x = env.command_manager.get_command(command_name)[:, 0]
    active = (command_x < -min_command_x).to(torch.float32)
    speed_score = torch.clamp(-asset.data.root_lin_vel_b[:, 0], min=0.0, max=max_speed) / max_speed
    command_scale = torch.clamp(-command_x / max(max_speed, 1.0e-6), min=0.0, max=1.0)
    return active * speed_score * (0.35 + 0.65 * command_scale)


def commanded_lateral_velocity_reward(
    env,
    command_name: str = "base_velocity",
    min_command_y: float = 0.05,
    max_speed: float = 0.55,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward body-frame lateral velocity in the commanded y direction."""
    asset = env.scene[asset_cfg.name]
    command_y = env.command_manager.get_command(command_name)[:, 1]
    active = (torch.abs(command_y) > min_command_y).to(torch.float32)
    speed_along_command = asset.data.root_lin_vel_b[:, 1] * torch.sign(command_y)
    speed_score = torch.clamp(speed_along_command, min=0.0, max=max_speed) / max_speed
    command_scale = torch.clamp(torch.abs(command_y) / max(max_speed, 1.0e-6), min=0.0, max=1.0)
    return active * speed_score * (0.35 + 0.65 * command_scale)


def stair_height_progress_reward(
    env,
    target_z: float,
    gate_x: float = 0.5,
    base_z: float = 0.35,
    step_height_range: tuple[float, float] | None = None,
    num_steps: int = 3,
    target_base_clearance: float = 0.30,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.75,
    max_roll_projected: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward lifting the base as the robot climbs."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    near_stair = (root_pos[:, 0] > gate_x).to(torch.float32)
    if step_height_range is None:
        target_height = torch.full_like(root_pos[:, 2], target_z)
    else:
        target_height = float(num_steps) * _terrain_level_step_height(env, step_height_range) + target_base_clearance
    height_progress = torch.clamp(
        (root_pos[:, 2] - base_z) / torch.clamp(target_height - base_z, min=1.0e-3),
        min=0.0,
        max=1.0,
    )
    return near_stair * height_progress * _upright_no_trunk_contact_gate(
        env,
        asset_cfg=asset_cfg,
        sensor_cfg=sensor_cfg,
        contact_threshold=contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
    )


def stair_foot_placement_reward(
    env,
    asset_cfg: SceneEntityCfg,
    foot_indices: tuple[int, ...],
    edge_x: float,
    target_height: float | None = None,
    step_height_range: tuple[float, float] | None = None,
    step_index: int = 1,
    x_margin: float = 0.08,
    z_margin: float = 0.04,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.80,
    max_roll_projected: float = 0.50,
) -> torch.Tensor:
    """Reward selected feet for getting onto the next tread."""
    asset = env.scene[asset_cfg.name]
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - env.scene.env_origins.unsqueeze(1)
    feet = foot_pos[:, list(foot_indices), :]
    x_ok = torch.sigmoid(12.0 * (feet[:, :, 0] - (edge_x + x_margin)))
    if step_height_range is None:
        target_height_tensor = torch.full((feet.shape[0],), float(target_height or 0.0), device=feet.device)
    else:
        target_height_tensor = float(step_index) * _terrain_level_step_height(env, step_height_range)
    z_ok = torch.sigmoid(18.0 * (feet[:, :, 2] - (target_height_tensor.unsqueeze(1) - z_margin)))
    centered = torch.exp(-torch.square(feet[:, :, 1] / 0.45))
    return torch.mean(x_ok * z_ok * centered, dim=1) * _upright_no_trunk_contact_gate(
        env,
        asset_cfg=asset_cfg,
        sensor_cfg=sensor_cfg,
        contact_threshold=contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
    )


def stair_foot_contact_on_step_reward(
    env,
    asset_cfg: SceneEntityCfg,
    contact_sensor_cfg: SceneEntityCfg,
    foot_indices: tuple[int, ...],
    edge_x: float,
    target_height: float | None = None,
    step_height_range: tuple[float, float] | None = None,
    step_index: int = 1,
    x_margin: float = 0.03,
    z_margin: float = 0.04,
    z_upper_margin: float = 0.10,
    lateral_std: float = 0.45,
    contact_threshold: float = 1.0,
    trunk_sensor_cfg: SceneEntityCfg | None = None,
    trunk_contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.80,
    max_roll_projected: float = 0.50,
) -> torch.Tensor:
    """Reward selected feet for contacting the top of a tread."""
    asset = env.scene[asset_cfg.name]
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - env.scene.env_origins.unsqueeze(1)
    feet = foot_pos[:, list(foot_indices), :]
    contact = _foot_contact(env, contact_sensor_cfg, contact_threshold).to(torch.float32)[:, list(foot_indices)]

    if step_height_range is None:
        target_height_tensor = torch.full((feet.shape[0],), float(target_height or 0.0), device=feet.device)
    else:
        target_height_tensor = float(step_index) * _terrain_level_step_height(env, step_height_range)
    tread_height = target_height_tensor.unsqueeze(1)

    x_ok = torch.sigmoid(14.0 * (feet[:, :, 0] - (edge_x + x_margin)))
    z_above_tread = torch.sigmoid(28.0 * (feet[:, :, 2] - (tread_height - z_margin)))
    z_near_tread = torch.sigmoid(28.0 * ((tread_height + z_upper_margin) - feet[:, :, 2]))
    centered = torch.exp(-torch.square(feet[:, :, 1] / lateral_std))
    score = x_ok * z_above_tread * z_near_tread * centered * contact
    return torch.mean(score, dim=1) * _upright_no_trunk_contact_gate(
        env,
        asset_cfg=asset_cfg,
        sensor_cfg=trunk_sensor_cfg,
        contact_threshold=trunk_contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
    )


def stair_base_on_step_reward(
    env,
    first_riser_x: float,
    step_depth: float,
    step_index: int,
    step_height_range: tuple[float, float],
    base_clearance: float = 0.20,
    x_fraction: float = 0.60,
    lateral_std: float = 0.45,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.72,
    max_roll_projected: float = 0.42,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward bringing the trunk over a specific stair tread instead of only touching it with front feet."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    step_height = _terrain_level_step_height(env, step_height_range)
    target_x = first_riser_x + (float(step_index) - 1.0 + x_fraction) * step_depth
    target_z = float(step_index) * step_height + base_clearance

    x_score = torch.sigmoid(8.0 * (root_pos[:, 0] - target_x))
    z_score = torch.sigmoid(14.0 * (root_pos[:, 2] - target_z))
    centered = torch.exp(-torch.square(root_pos[:, 1] / lateral_std))
    return x_score * z_score * centered * _upright_no_trunk_contact_gate(
        env,
        asset_cfg=asset_cfg,
        sensor_cfg=sensor_cfg,
        contact_threshold=contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
    )


def stair_base_height_over_step_reward(
    env,
    first_riser_x: float,
    step_index: int,
    step_height_range: tuple[float, float],
    base_clearance: float = 0.28,
    gate_margin: float = -0.15,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.72,
    max_roll_projected: float = 0.42,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward raising the trunk to a viable climbing height near or past a riser."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    step_height = _terrain_level_step_height(env, step_height_range)
    target_z = float(step_index) * step_height + base_clearance
    near_or_past_riser = torch.sigmoid(10.0 * (root_pos[:, 0] - (first_riser_x + gate_margin)))
    height_score = torch.sigmoid(18.0 * (root_pos[:, 2] - target_z))
    return near_or_past_riser * height_score * _upright_no_trunk_contact_gate(
        env,
        asset_cfg=asset_cfg,
        sensor_cfg=sensor_cfg,
        contact_threshold=contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
    )


def stair_rear_feet_forward_reward(
    env,
    asset_cfg: SceneEntityCfg,
    edge_x: float,
    foot_indices: tuple[int, ...] = (2, 3),
    x_margin: float = -0.05,
    lateral_std: float = 0.45,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.80,
    max_roll_projected: float = 0.50,
) -> torch.Tensor:
    """Reward rear feet for moving forward to follow the body over the first riser."""
    asset = env.scene[asset_cfg.name]
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - env.scene.env_origins.unsqueeze(1)
    rear_feet = foot_pos[:, list(foot_indices), :]
    x_score = torch.sigmoid(10.0 * (rear_feet[:, :, 0] - (edge_x + x_margin)))
    centered = torch.exp(-torch.square(rear_feet[:, :, 1] / lateral_std))
    return torch.mean(x_score * centered, dim=1) * _upright_no_trunk_contact_gate(
        env,
        asset_cfg=SceneEntityCfg("robot"),
        sensor_cfg=sensor_cfg,
        contact_threshold=contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
    )


def stair_rear_feet_min_x_progress_reward(
    env,
    asset_cfg: SceneEntityCfg,
    first_riser_x: float,
    foot_indices: tuple[int, ...] = (2, 3),
    start_margin: float = -0.22,
    target_margin: float = -0.02,
    body_gate_margin: float = -0.12,
    lateral_std: float = 0.45,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.80,
    max_roll_projected: float = 0.50,
) -> torch.Tensor:
    """Reward both rear feet, not just the average rear foot, for catching up to the first riser."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - env.scene.env_origins.unsqueeze(1)
    rear_feet = foot_pos[:, list(foot_indices), :]
    rear_min_x = torch.min(rear_feet[:, :, 0], dim=1).values
    start_x = first_riser_x + start_margin
    target_x = first_riser_x + target_margin
    progress = torch.clamp((rear_min_x - start_x) / max(target_x - start_x, 1.0e-3), min=0.0, max=1.0)
    body_gate = torch.sigmoid(12.0 * (root_pos[:, 0] - (first_riser_x + body_gate_margin)))
    centered = torch.exp(-torch.square(torch.mean(rear_feet[:, :, 1], dim=1) / lateral_std))
    return progress * body_gate * centered * _upright_no_trunk_contact_gate(
        env,
        asset_cfg=SceneEntityCfg("robot"),
        sensor_cfg=sensor_cfg,
        contact_threshold=contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
    )


def stair_rear_feet_xz_contact_reward(
    env,
    asset_cfg: SceneEntityCfg,
    contact_sensor_cfg: SceneEntityCfg,
    first_riser_x: float,
    step_height_range: tuple[float, float],
    foot_indices: tuple[int, ...] = (2, 3),
    step_index: int = 1,
    foot_x_margin: float = -0.02,
    foot_z_margin: float = 0.00,
    x_std: float = 0.12,
    z_std: float = 0.07,
    lateral_std: float = 0.28,
    contact_threshold: float = 0.5,
    min_contacts_for_bonus: int = 1,
    body_gate_margin: float = -0.08,
    trunk_sensor_cfg: SceneEntityCfg | None = None,
    trunk_contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.76,
    max_roll_projected: float = 0.50,
    aggregation: str = "mean",
) -> torch.Tensor:
    """Reward rear feet only when they move forward and lift to the stair tread together."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - env.scene.env_origins.unsqueeze(1)
    rear_feet = foot_pos[:, list(foot_indices), :]
    step_height = float(step_index) * _terrain_level_step_height(env, step_height_range)

    target_x = first_riser_x + foot_x_margin
    x_score = torch.sigmoid((rear_feet[:, :, 0] - target_x) / x_std)
    z_score = torch.sigmoid((rear_feet[:, :, 2] - (step_height.unsqueeze(1) - foot_z_margin)) / z_std)
    lateral_score = torch.exp(-torch.square(rear_feet[:, :, 1] / lateral_std))
    per_foot_score = x_score * z_score * lateral_score
    if aggregation == "mean":
        foot_score = torch.mean(per_foot_score, dim=1)
    elif aggregation == "min":
        foot_score = torch.min(per_foot_score, dim=1).values
    else:
        raise ValueError(f"Unsupported rear foot aggregation: {aggregation!r}.")

    contact = _foot_contact(env, contact_sensor_cfg, contact_threshold).to(torch.float32)[:, list(foot_indices)]
    contact_score = torch.mean(contact, dim=1)
    contact_count = torch.sum(contact, dim=1)
    contact_bonus = (contact_count >= min_contacts_for_bonus).to(torch.float32)
    body_gate = torch.sigmoid(12.0 * (root_pos[:, 0] - (first_riser_x + body_gate_margin)))
    return foot_score * (0.35 + 0.45 * contact_score + 0.20 * contact_bonus) * body_gate * _upright_no_trunk_contact_gate(
        env,
        asset_cfg=SceneEntityCfg("robot"),
        sensor_cfg=trunk_sensor_cfg,
        contact_threshold=trunk_contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
    )


def stair_rear_feet_low_after_base_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    first_riser_x: float,
    step_height_range: tuple[float, float],
    foot_indices: tuple[int, ...] = (2, 3),
    base_x_margin: float = 0.08,
    foot_x_margin: float = -0.01,
    foot_z_margin: float = 0.015,
    x_std: float = 0.08,
    z_std: float = 0.035,
    lateral_std: float = 0.22,
    max_pitch_projected: float = 0.72,
    max_roll_projected: float = 0.48,
) -> torch.Tensor:
    """Penalize leaving rear feet below the first tread after the base has moved onto it."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - env.scene.env_origins.unsqueeze(1)
    rear_feet = foot_pos[:, list(foot_indices), :]
    step_height = _terrain_level_step_height(env, step_height_range)

    base_gate = torch.sigmoid((root_pos[:, 0] - (first_riser_x + base_x_margin)) / x_std)
    rear_forward = torch.sigmoid((rear_feet[:, :, 0] - (first_riser_x + foot_x_margin)) / x_std)
    rear_low = torch.sigmoid((step_height.unsqueeze(1) - foot_z_margin - rear_feet[:, :, 2]) / z_std)
    centered = torch.exp(-torch.square(rear_feet[:, :, 1] / lateral_std))
    rear_low_score = torch.mean(rear_forward * rear_low * centered, dim=1)

    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])
    upright = (gravity_xy[:, 0] < max_pitch_projected) & (gravity_xy[:, 1] < max_roll_projected)
    return base_gate * rear_low_score * upright.to(torch.float32)


def stair_near_goal_heading_reward(
    env,
    target_x: float,
    step_height_range: tuple[float, float],
    target_base_clearance: float = 0.24,
    num_steps: int = 1,
    x_fraction: float = 0.74,
    min_height_fraction: float = 0.60,
    yaw_std: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward staying pointed forward once the robot is near the stair completion state."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    target_height = float(num_steps) * _terrain_level_step_height(env, step_height_range) + target_base_clearance
    near_goal = (root_pos[:, 0] > x_fraction * target_x) & (root_pos[:, 2] > min_height_fraction * target_height)
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    return near_goal.to(torch.float32) * torch.exp(-torch.square(yaw / yaw_std))


def stair_base_with_feet_on_step_reward(
    env,
    asset_cfg: SceneEntityCfg,
    contact_sensor_cfg: SceneEntityCfg,
    foot_indices: tuple[int, ...],
    first_riser_x: float,
    step_depth: float,
    step_height_range: tuple[float, float],
    step_index: int = 1,
    base_clearance: float = 0.24,
    base_x_fraction: float = 0.35,
    foot_x_margin: float = 0.02,
    foot_z_margin: float = 0.05,
    contact_threshold: float = 0.5,
    trunk_sensor_cfg: SceneEntityCfg | None = None,
    trunk_contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.70,
    max_roll_projected: float = 0.48,
) -> torch.Tensor:
    """Reward getting the trunk and selected feet onto a stair tread together."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - env.scene.env_origins.unsqueeze(1)
    feet = foot_pos[:, list(foot_indices), :]
    contact = _foot_contact(env, contact_sensor_cfg, contact_threshold).to(torch.float32)[:, list(foot_indices)]

    step_height = _terrain_level_step_height(env, step_height_range)
    target_base_x = first_riser_x + (float(step_index) - 1.0 + base_x_fraction) * step_depth
    target_base_z = float(step_index) * step_height + base_clearance
    base_x_score = torch.sigmoid(10.0 * (root_pos[:, 0] - target_base_x))
    base_z_score = torch.sigmoid(18.0 * (root_pos[:, 2] - target_base_z))

    foot_x_score = torch.sigmoid(14.0 * (feet[:, :, 0] - (first_riser_x + foot_x_margin)))
    foot_z_score = torch.sigmoid(24.0 * (feet[:, :, 2] - (float(step_index) * step_height.unsqueeze(1) - foot_z_margin)))
    foot_score = torch.mean(foot_x_score * foot_z_score * contact, dim=1)
    return base_x_score * base_z_score * foot_score * _upright_no_trunk_contact_gate(
        env,
        asset_cfg=asset_cfg,
        sensor_cfg=trunk_sensor_cfg,
        contact_threshold=trunk_contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
    )


def stair_base_with_feet_pose_on_step_reward(
    env,
    asset_cfg: SceneEntityCfg,
    foot_indices: tuple[int, ...],
    first_riser_x: float,
    step_depth: float,
    step_height_range: tuple[float, float],
    step_index: int = 1,
    base_clearance: float = 0.23,
    base_x_fraction: float = 0.32,
    foot_x_margin: float = -0.04,
    foot_z_margin: float = 0.08,
    trunk_sensor_cfg: SceneEntityCfg | None = None,
    trunk_contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.78,
    max_roll_projected: float = 0.55,
) -> torch.Tensor:
    """Reward a soft stage where the trunk and feet are positioned for a stair completion."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - env.scene.env_origins.unsqueeze(1)
    feet = foot_pos[:, list(foot_indices), :]

    step_height = _terrain_level_step_height(env, step_height_range)
    target_base_x = first_riser_x + (float(step_index) - 1.0 + base_x_fraction) * step_depth
    target_base_z = float(step_index) * step_height + base_clearance
    base_x_score = torch.sigmoid(9.0 * (root_pos[:, 0] - target_base_x))
    base_z_score = torch.sigmoid(14.0 * (root_pos[:, 2] - target_base_z))

    foot_x_score = torch.sigmoid(10.0 * (feet[:, :, 0] - (first_riser_x + foot_x_margin)))
    foot_z_score = torch.sigmoid(16.0 * (feet[:, :, 2] - (float(step_index) * step_height.unsqueeze(1) - foot_z_margin)))
    foot_score = torch.mean(foot_x_score * foot_z_score, dim=1)
    return base_x_score * base_z_score * foot_score * _upright_no_trunk_contact_gate(
        env,
        asset_cfg=asset_cfg,
        sensor_cfg=trunk_sensor_cfg,
        contact_threshold=trunk_contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
    )


def stair_low_base_at_riser_penalty(
    env,
    first_riser_x: float,
    step_height_range: tuple[float, float],
    min_base_clearance: float = 0.23,
    x_window: tuple[float, float] = (-0.05, 0.45),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize pushing over the first riser while the trunk stays below a climbing posture."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    step_height = _terrain_level_step_height(env, step_height_range)
    lower_x = first_riser_x + x_window[0]
    upper_x = first_riser_x + x_window[1]
    in_window = torch.sigmoid(18.0 * (root_pos[:, 0] - lower_x)) * torch.sigmoid(18.0 * (upper_x - root_pos[:, 0]))
    low_base = torch.sigmoid(18.0 * (step_height + min_base_clearance - root_pos[:, 2]))
    return in_window * low_base


def stair_low_base_at_riser_failure(
    env,
    first_riser_x: float,
    step_height_range: tuple[float, float],
    min_base_clearance: float = 0.25,
    x_window: tuple[float, float] = (-0.05, 0.42),
    grace_time_s: float = 0.7,
    max_speed_x: float | None = 0.08,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the robot drives into the riser with the base still too low."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    step_height = _terrain_level_step_height(env, step_height_range)
    lower_x = first_riser_x + x_window[0]
    upper_x = first_riser_x + x_window[1]
    in_window = (root_pos[:, 0] > lower_x) & (root_pos[:, 0] < upper_x)
    low_base = root_pos[:, 2] < step_height + min_base_clearance
    past_grace = env.episode_length_buf.to(torch.float32) * env.step_dt > grace_time_s
    if max_speed_x is None:
        slow_or_stopped = torch.ones_like(low_base)
    else:
        slow_or_stopped = asset.data.root_lin_vel_w[:, 0] < max_speed_x
    return in_window & low_base & past_grace & slow_or_stopped


def stair_goal_reward(
    env,
    target_x: float,
    target_z: float,
    xy_std: float = 0.8,
    z_std: float = 0.6,
    step_height_range: tuple[float, float] | None = None,
    num_steps: int = 3,
    target_base_clearance: float = 0.30,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.65,
    max_roll_projected: float = 0.40,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward proximity to a pose on the upper platform."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    x_error = torch.clamp(target_x - root_pos[:, 0], min=0.0)
    if step_height_range is None:
        target_height = torch.full_like(root_pos[:, 2], target_z)
    else:
        target_height = float(num_steps) * _terrain_level_step_height(env, step_height_range) + target_base_clearance
    z_error = torch.clamp(target_height - root_pos[:, 2], min=0.0)
    return torch.exp(-torch.square(x_error / xy_std) - torch.square(z_error / z_std)) * _upright_no_trunk_contact_gate(
        env,
        asset_cfg=asset_cfg,
        sensor_cfg=sensor_cfg,
        contact_threshold=contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
    )


def stair_lateral_drift_penalty(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize drifting away from the stair centerline."""
    asset = env.scene[asset_cfg.name]
    root_y = asset.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    return torch.square(root_y)


def stair_yaw_drift_penalty(
    env,
    yaw_allowance: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize turning away from the stair direction."""
    asset = env.scene[asset_cfg.name]
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    yaw_excess = torch.clamp(torch.abs(yaw) - yaw_allowance, min=0.0)
    return torch.square(yaw_excess)


def stair_bad_yaw(
    env,
    max_yaw: float = 1.15,
    gate_x: float = 0.55,
    grace_time_s: float = 0.8,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the robot turns sideways after it has engaged the stair."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    past_grace = env.episode_length_buf.to(torch.float32) * env.step_dt > grace_time_s
    near_stair = root_pos[:, 0] > gate_x
    return near_stair & past_grace & (torch.abs(yaw) > max_yaw)


def stair_tilt_penalty(
    env,
    pitch_allowance: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize roll and excessive pitch while allowing the body to lean during climbing."""
    asset = env.scene[asset_cfg.name]
    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])
    pitch_excess = torch.clamp(gravity_xy[:, 0] - pitch_allowance, min=0.0)
    roll = gravity_xy[:, 1]
    return torch.square(pitch_excess) + 2.0 * torch.square(roll)


def stair_stuck_penalty(
    env,
    command_name: str = "base_velocity",
    min_command_x: float = 0.2,
    min_speed_x: float = 0.05,
    before_goal_x: float = 2.4,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize commanded forward motion with almost no forward progress."""
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    root_x = asset.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    commanded = command[:, 0] > min_command_x
    slow = asset.data.root_lin_vel_w[:, 0] < min_speed_x
    before_goal = root_x < before_goal_x
    return (commanded & slow & before_goal).to(torch.float32)


def stair_near_goal_timeout_penalty(
    env,
    target_x: float,
    step_height_range: tuple[float, float],
    target_base_clearance: float = 0.24,
    num_steps: int = 1,
    min_progress_fraction: float = 0.72,
    min_height_fraction: float = 0.62,
    grace_time_s: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize lingering near the stage goal without satisfying the success condition."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    target_height = float(num_steps) * _terrain_level_step_height(env, step_height_range) + target_base_clearance
    near_x = root_pos[:, 0] > min_progress_fraction * target_x
    near_z = root_pos[:, 2] > min_height_fraction * target_height
    past_grace = env.episode_length_buf.to(torch.float32) * env.step_dt > grace_time_s
    return (near_x & near_z & past_grace).to(torch.float32)


def stair_final_approach_reward(
    env,
    target_x: float,
    step_height_range: tuple[float, float],
    target_base_clearance: float = 0.24,
    num_steps: int = 1,
    start_fraction: float = 0.72,
    min_height_fraction: float = 0.55,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward closing the last gap to the stage target instead of lingering near it."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    target_height = float(num_steps) * _terrain_level_step_height(env, step_height_range) + target_base_clearance
    start_x = start_fraction * target_x
    x_progress = torch.clamp((root_pos[:, 0] - start_x) / max(target_x - start_x, 1.0e-3), min=0.0, max=1.0)
    height_gate = torch.sigmoid(16.0 * (root_pos[:, 2] - min_height_fraction * target_height))
    return x_progress * height_gate


def trunk_contact_penalty(
    env,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize trunk contacts without immediately terminating the episode."""
    contact = _foot_contact(env, sensor_cfg, threshold).to(torch.float32)
    return torch.sum(contact, dim=1)


def _upright_no_trunk_contact_gate(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg | None,
    contact_threshold: float,
    max_pitch_projected: float,
    max_roll_projected: float,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])
    upright = (gravity_xy[:, 0] < max_pitch_projected) & (gravity_xy[:, 1] < max_roll_projected)
    if sensor_cfg is None:
        no_trunk_contact = torch.ones_like(upright)
    else:
        no_trunk_contact = ~torch.any(_foot_contact(env, sensor_cfg, contact_threshold), dim=1)
    return (upright & no_trunk_contact).to(torch.float32)


def stair_success_reward(
    env,
    target_x: float,
    target_z: float,
    step_height_range: tuple[float, float] | None = None,
    num_steps: int = 3,
    target_base_clearance: float = 0.30,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.55,
    max_roll_projected: float = 0.55,
    max_yaw: float | None = None,
    max_abs_y: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sparse reward when the base reaches the upper platform."""
    return stair_climb_success(
        env,
        target_x=target_x,
        target_z=target_z,
        step_height_range=step_height_range,
        num_steps=num_steps,
        target_base_clearance=target_base_clearance,
        sensor_cfg=sensor_cfg,
        contact_threshold=contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
        max_yaw=max_yaw,
        max_abs_y=max_abs_y,
        asset_cfg=asset_cfg,
    ).to(torch.float32)


def stair_success_with_rear_feet_reward(
    env,
    target_x: float,
    target_z: float,
    first_riser_x: float,
    step_height_range: tuple[float, float] | None = None,
    num_steps: int = 1,
    target_base_clearance: float = 0.24,
    foot_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    rear_foot_indices: tuple[int, ...] = (2, 3),
    foot_contact_sensor_cfg: SceneEntityCfg | None = None,
    rear_contact_threshold: float = 0.5,
    min_rear_contacts: int = 1,
    foot_x_margin: float = 0.0,
    foot_z_margin: float = 0.06,
    foot_z_upper_margin: float = 0.16,
    foot_lateral_tolerance: float = 0.65,
    trunk_sensor_cfg: SceneEntityCfg | None = None,
    trunk_contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.55,
    max_roll_projected: float = 0.55,
    max_yaw: float | None = None,
    max_abs_y: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sparse reward for reaching the stair with the base and rear feet in a stable pose."""
    return stair_climb_success_with_rear_feet(
        env,
        target_x=target_x,
        target_z=target_z,
        first_riser_x=first_riser_x,
        step_height_range=step_height_range,
        num_steps=num_steps,
        target_base_clearance=target_base_clearance,
        foot_asset_cfg=foot_asset_cfg,
        rear_foot_indices=rear_foot_indices,
        foot_contact_sensor_cfg=foot_contact_sensor_cfg,
        rear_contact_threshold=rear_contact_threshold,
        min_rear_contacts=min_rear_contacts,
        foot_x_margin=foot_x_margin,
        foot_z_margin=foot_z_margin,
        foot_z_upper_margin=foot_z_upper_margin,
        foot_lateral_tolerance=foot_lateral_tolerance,
        trunk_sensor_cfg=trunk_sensor_cfg,
        trunk_contact_threshold=trunk_contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
        max_yaw=max_yaw,
        max_abs_y=max_abs_y,
        asset_cfg=asset_cfg,
    ).to(torch.float32)


def stair_front_feet_on_step_success_reward(
    env,
    target_x: float,
    first_riser_x: float,
    step_height_range: tuple[float, float],
    step_index: int = 1,
    target_base_clearance: float = 0.15,
    foot_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    front_foot_indices: tuple[int, ...] = (0, 1),
    foot_contact_sensor_cfg: SceneEntityCfg | None = None,
    front_contact_threshold: float = 0.5,
    min_front_feet: int = 1,
    min_front_contacts: int = 1,
    foot_x_margin: float = -0.01,
    foot_z_margin: float = 0.01,
    foot_z_upper_margin: float = 0.13,
    foot_lateral_tolerance: float = 0.34,
    trunk_sensor_cfg: SceneEntityCfg | None = None,
    trunk_contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.76,
    max_roll_projected: float = 0.52,
    max_yaw: float | None = None,
    max_abs_y: float | None = None,
    min_steps: int = 4,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sparse reward for the edge-commit subtask: front feet must actually touch the tread."""
    return stair_front_feet_on_step_success(
        env,
        target_x=target_x,
        first_riser_x=first_riser_x,
        step_height_range=step_height_range,
        step_index=step_index,
        target_base_clearance=target_base_clearance,
        foot_asset_cfg=foot_asset_cfg,
        front_foot_indices=front_foot_indices,
        foot_contact_sensor_cfg=foot_contact_sensor_cfg,
        front_contact_threshold=front_contact_threshold,
        min_front_feet=min_front_feet,
        min_front_contacts=min_front_contacts,
        foot_x_margin=foot_x_margin,
        foot_z_margin=foot_z_margin,
        foot_z_upper_margin=foot_z_upper_margin,
        foot_lateral_tolerance=foot_lateral_tolerance,
        trunk_sensor_cfg=trunk_sensor_cfg,
        trunk_contact_threshold=trunk_contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
        max_yaw=max_yaw,
        max_abs_y=max_abs_y,
        min_steps=min_steps,
        asset_cfg=asset_cfg,
    ).to(torch.float32)


def stair_climb_success(
    env,
    target_x: float,
    target_z: float,
    step_height_range: tuple[float, float] | None = None,
    num_steps: int = 3,
    target_base_clearance: float = 0.30,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.55,
    max_roll_projected: float = 0.55,
    max_yaw: float | None = None,
    max_abs_y: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate successfully once the robot reaches the upper platform in a stable pose."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    if step_height_range is None:
        target_height = torch.full_like(root_pos[:, 2], target_z)
    else:
        target_height = float(num_steps) * _terrain_level_step_height(env, step_height_range) + target_base_clearance
    stable_pitch = torch.abs(asset.data.projected_gravity_b[:, 0]) < max_pitch_projected
    stable_roll = torch.abs(asset.data.projected_gravity_b[:, 1]) < max_roll_projected
    if max_yaw is None:
        stable_yaw = torch.ones_like(stable_roll)
    else:
        _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        stable_yaw = torch.abs(yaw) < max_yaw
    if max_abs_y is None:
        centered = torch.ones_like(stable_roll)
    else:
        centered = torch.abs(root_pos[:, 1]) <= max_abs_y
    if sensor_cfg is None:
        no_trunk_contact = torch.ones_like(stable_roll)
    else:
        no_trunk_contact = ~torch.any(_foot_contact(env, sensor_cfg, contact_threshold), dim=1)
    return (
        (root_pos[:, 0] >= target_x)
        & (root_pos[:, 2] >= target_height)
        & stable_pitch
        & stable_roll
        & stable_yaw
        & centered
        & no_trunk_contact
    )


def stair_front_feet_on_step_success(
    env,
    target_x: float,
    first_riser_x: float,
    step_height_range: tuple[float, float],
    step_index: int = 1,
    target_base_clearance: float = 0.15,
    foot_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    front_foot_indices: tuple[int, ...] = (0, 1),
    foot_contact_sensor_cfg: SceneEntityCfg | None = None,
    front_contact_threshold: float = 0.5,
    min_front_feet: int = 1,
    min_front_contacts: int = 1,
    foot_x_margin: float = -0.01,
    foot_z_margin: float = 0.01,
    foot_z_upper_margin: float = 0.13,
    foot_lateral_tolerance: float = 0.34,
    trunk_sensor_cfg: SceneEntityCfg | None = None,
    trunk_contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.76,
    max_roll_projected: float = 0.52,
    max_yaw: float | None = None,
    max_abs_y: float | None = None,
    min_steps: int = 4,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the body crosses the first riser and front feet contact the first tread."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    step_height = float(step_index) * _terrain_level_step_height(env, step_height_range)
    min_base_z = step_height + target_base_clearance

    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])
    stable_pitch = gravity_xy[:, 0] < max_pitch_projected
    stable_roll = gravity_xy[:, 1] < max_roll_projected
    if max_yaw is None:
        stable_yaw = torch.ones_like(stable_roll)
    else:
        _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        stable_yaw = torch.abs(yaw) < max_yaw
    if max_abs_y is None:
        centered = torch.ones_like(stable_roll)
    else:
        centered = torch.abs(root_pos[:, 1]) <= max_abs_y
    if trunk_sensor_cfg is None:
        no_trunk_contact = torch.ones_like(stable_roll)
    else:
        no_trunk_contact = ~torch.any(_foot_contact(env, trunk_sensor_cfg, trunk_contact_threshold), dim=1)

    foot_asset = env.scene[foot_asset_cfg.name]
    foot_pos = foot_asset.data.body_pos_w[:, foot_asset_cfg.body_ids, :] - env.scene.env_origins.unsqueeze(1)
    front_feet = foot_pos[:, list(front_foot_indices), :]
    foot_x_ok = front_feet[:, :, 0] >= first_riser_x + foot_x_margin
    foot_z_ok = (front_feet[:, :, 2] >= step_height.unsqueeze(1) - foot_z_margin) & (
        front_feet[:, :, 2] <= step_height.unsqueeze(1) + foot_z_upper_margin
    )
    foot_y_ok = torch.abs(front_feet[:, :, 1]) <= foot_lateral_tolerance
    front_pose_count = torch.sum((foot_x_ok & foot_z_ok & foot_y_ok).to(torch.int64), dim=1)
    front_pose_ok = front_pose_count >= min_front_feet

    if foot_contact_sensor_cfg is None or min_front_contacts <= 0:
        front_contact_ok = torch.ones_like(front_pose_ok)
    else:
        contact = _foot_contact(env, foot_contact_sensor_cfg, front_contact_threshold).to(torch.int64)
        contact_count = torch.sum(contact[:, list(front_foot_indices)], dim=1)
        front_contact_ok = contact_count >= min_front_contacts

    return (
        (env.episode_length_buf >= min_steps)
        & (root_pos[:, 0] >= target_x)
        & (root_pos[:, 2] >= min_base_z)
        & stable_pitch
        & stable_roll
        & stable_yaw
        & centered
        & no_trunk_contact
        & front_pose_ok
        & front_contact_ok
    )


def stair_climb_success_with_rear_feet(
    env,
    target_x: float,
    target_z: float,
    first_riser_x: float,
    step_height_range: tuple[float, float] | None = None,
    num_steps: int = 1,
    target_base_clearance: float = 0.24,
    foot_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    rear_foot_indices: tuple[int, ...] = (2, 3),
    foot_contact_sensor_cfg: SceneEntityCfg | None = None,
    rear_contact_threshold: float = 0.5,
    min_rear_contacts: int = 1,
    foot_x_margin: float = 0.0,
    foot_z_margin: float = 0.06,
    foot_z_upper_margin: float = 0.16,
    foot_lateral_tolerance: float = 0.65,
    trunk_sensor_cfg: SceneEntityCfg | None = None,
    trunk_contact_threshold: float = 1.0,
    max_pitch_projected: float = 0.55,
    max_roll_projected: float = 0.55,
    max_yaw: float | None = None,
    max_abs_y: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate successfully only when the base and rear feet have completed the step."""
    base_success = stair_climb_success(
        env,
        target_x=target_x,
        target_z=target_z,
        step_height_range=step_height_range,
        num_steps=num_steps,
        target_base_clearance=target_base_clearance,
        sensor_cfg=trunk_sensor_cfg,
        contact_threshold=trunk_contact_threshold,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
        max_yaw=max_yaw,
        max_abs_y=max_abs_y,
        asset_cfg=asset_cfg,
    )

    foot_asset = env.scene[foot_asset_cfg.name]
    foot_pos = foot_asset.data.body_pos_w[:, foot_asset_cfg.body_ids, :] - env.scene.env_origins.unsqueeze(1)
    rear_feet = foot_pos[:, list(rear_foot_indices), :]
    if step_height_range is None:
        tread_height = torch.clamp(
            torch.full_like(rear_feet[:, 0, 2], target_z - target_base_clearance),
            min=0.0,
        )
    else:
        tread_height = float(num_steps) * _terrain_level_step_height(env, step_height_range)

    rear_x_ok = rear_feet[:, :, 0] >= first_riser_x + foot_x_margin
    rear_z_ok = (rear_feet[:, :, 2] >= tread_height.unsqueeze(1) - foot_z_margin) & (
        rear_feet[:, :, 2] <= tread_height.unsqueeze(1) + foot_z_upper_margin
    )
    rear_lateral_ok = torch.abs(rear_feet[:, :, 1]) <= foot_lateral_tolerance
    rear_pose_ok = torch.all(rear_x_ok & rear_z_ok & rear_lateral_ok, dim=1)

    if foot_contact_sensor_cfg is None or min_rear_contacts <= 0:
        rear_contact_ok = torch.ones_like(base_success)
    else:
        contact = _foot_contact(env, foot_contact_sensor_cfg, rear_contact_threshold).to(torch.int64)
        rear_contact_count = torch.sum(contact[:, list(rear_foot_indices)], dim=1)
        rear_contact_ok = rear_contact_count >= min_rear_contacts

    return base_success & rear_pose_ok & rear_contact_ok


def stair_bridge_success(
    env,
    target_x: float,
    min_base_height: float = 0.24,
    max_abs_y: float | None = None,
    max_pitch_projected: float = 0.35,
    max_roll_projected: float = 0.28,
    max_yaw: float = 0.45,
    min_steps: int = 8,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate successfully when the robot reaches a stable pre-climb handoff pose."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])
    centered = torch.ones_like(root_pos[:, 0], dtype=torch.bool)
    if max_abs_y is not None:
        centered = torch.abs(root_pos[:, 1]) <= max_abs_y
    return (
        (env.episode_length_buf >= min_steps)
        & (root_pos[:, 0] >= target_x)
        & centered
        & (root_pos[:, 2] >= min_base_height)
        & (gravity_xy[:, 0] < max_pitch_projected)
        & (gravity_xy[:, 1] < max_roll_projected)
        & (torch.abs(yaw) < max_yaw)
    )


def stair_bridge_success_reward(
    env,
    target_x: float,
    min_base_height: float = 0.24,
    max_abs_y: float | None = None,
    max_pitch_projected: float = 0.35,
    max_roll_projected: float = 0.28,
    max_yaw: float = 0.45,
    min_steps: int = 8,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sparse reward for a stable pre-climb bridge handoff."""
    return stair_bridge_success(
        env,
        target_x=target_x,
        min_base_height=min_base_height,
        max_abs_y=max_abs_y,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
        max_yaw=max_yaw,
        min_steps=min_steps,
        asset_cfg=asset_cfg,
    ).to(torch.float32)


def stair_bridge_handoff_reward(
    env,
    target_x: float,
    target_base_height: float = 0.32,
    x_std: float = 0.18,
    y_std: float | None = None,
    height_std: float = 0.12,
    yaw_std: float = 0.22,
    pitch_std: float = 0.24,
    roll_std: float = 0.20,
    max_speed: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense reward for reaching a stable bridge handoff state before the final climb."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])
    x_error = torch.clamp(target_x - root_pos[:, 0], min=0.0)
    height_error = root_pos[:, 2] - target_base_height
    speed = torch.linalg.norm(asset.data.root_lin_vel_w[:, :2], dim=1)
    y_term = torch.zeros_like(x_error)
    if y_std is not None:
        y_term = torch.square(root_pos[:, 1] / y_std)
    pose_score = torch.exp(
        -torch.square(x_error / x_std)
        - y_term
        - torch.square(height_error / height_std)
        - torch.square(yaw / yaw_std)
        - torch.square(gravity_xy[:, 0] / pitch_std)
        - torch.square(gravity_xy[:, 1] / roll_std)
    )
    speed_gate = torch.clamp(speed / max_speed, min=0.0, max=1.0)
    return pose_score * (0.35 + 0.65 * speed_gate)


def stair_bridge_forward_band_reward(
    env,
    start_x: float,
    target_x: float,
    max_speed: float = 0.45,
    yaw_allowance: float = 0.35,
    roll_allowance: float = 0.32,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward controlled forward movement in the bridge band while preserving heading."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    roll = torch.abs(asset.data.projected_gravity_b[:, 1])
    in_band = ((root_pos[:, 0] >= start_x) & (root_pos[:, 0] <= target_x + 0.08)).to(torch.float32)
    progress = torch.clamp((root_pos[:, 0] - start_x) / max(target_x - start_x, 1.0e-3), min=0.0, max=1.0)
    speed = torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0, max=max_speed) / max_speed
    heading_gate = torch.exp(-torch.square(torch.clamp(torch.abs(yaw) - yaw_allowance, min=0.0) / 0.25))
    roll_gate = torch.exp(-torch.square(torch.clamp(roll - roll_allowance, min=0.0) / 0.20))
    return in_band * (0.55 * progress + 0.45 * speed) * heading_gate * roll_gate


def stair_bridge_xz_progress_reward(
    env,
    start_x: float,
    target_x: float,
    target_base_height: float,
    base_z: float = 0.27,
    y_std: float = 0.12,
    yaw_std: float = 0.22,
    pitch_allowance: float = 0.55,
    roll_allowance: float = 0.32,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward progress only when forward motion and base lift happen together."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])

    x_progress = torch.clamp((root_pos[:, 0] - start_x) / max(target_x - start_x, 1.0e-3), min=0.0, max=1.0)
    z_progress = torch.clamp(
        (root_pos[:, 2] - base_z) / max(target_base_height - base_z, 1.0e-3),
        min=0.0,
        max=1.0,
    )
    center_gate = torch.exp(-torch.square(root_pos[:, 1] / y_std))
    yaw_gate = torch.exp(-torch.square(yaw / yaw_std))
    pitch_gate = torch.exp(-torch.square(torch.clamp(gravity_xy[:, 0] - pitch_allowance, min=0.0) / 0.18))
    roll_gate = torch.exp(-torch.square(torch.clamp(gravity_xy[:, 1] - roll_allowance, min=0.0) / 0.16))
    return x_progress * z_progress * center_gate * yaw_gate * pitch_gate * roll_gate


def stair_bridge_height_hold_reward(
    env,
    x_gate: float,
    target_x: float,
    target_base_height: float,
    height_std: float = 0.045,
    y_std: float = 0.11,
    yaw_std: float = 0.18,
    pitch_allowance: float = 0.55,
    roll_allowance: float = 0.32,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward carrying the lifted base forward instead of dropping after the initial pop-up."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])

    in_band = torch.sigmoid(18.0 * (root_pos[:, 0] - x_gate)) * torch.sigmoid(18.0 * (target_x + 0.05 - root_pos[:, 0]))
    x_score = torch.clamp((root_pos[:, 0] - x_gate) / max(target_x - x_gate, 1.0e-3), min=0.0, max=1.0)
    height_score = torch.exp(-torch.square(torch.clamp(target_base_height - root_pos[:, 2], min=0.0) / height_std))
    center_gate = torch.exp(-torch.square(root_pos[:, 1] / y_std))
    yaw_gate = torch.exp(-torch.square(yaw / yaw_std))
    pitch_gate = torch.exp(-torch.square(torch.clamp(gravity_xy[:, 0] - pitch_allowance, min=0.0) / 0.18))
    roll_gate = torch.exp(-torch.square(torch.clamp(gravity_xy[:, 1] - roll_allowance, min=0.0) / 0.16))
    return in_band * (0.35 + 0.65 * x_score) * height_score * center_gate * yaw_gate * pitch_gate * roll_gate


def stair_handoff_success(
    env,
    target_x: float,
    max_x: float | None = None,
    min_base_height: float = 0.27,
    max_abs_y: float = 0.18,
    max_pitch_projected: float = 0.28,
    max_roll_projected: float = 0.22,
    max_yaw: float = 0.25,
    min_steps: int = 12,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate successfully at a stable pre-climb handoff pose before the riser."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])
    x_ok = root_pos[:, 0] >= target_x
    if max_x is not None:
        x_ok &= root_pos[:, 0] <= max_x
    if sensor_cfg is None:
        no_trunk_contact = torch.ones_like(x_ok)
    else:
        no_trunk_contact = ~torch.any(_foot_contact(env, sensor_cfg, contact_threshold), dim=1)
    return (
        (env.episode_length_buf >= min_steps)
        & x_ok
        & (root_pos[:, 2] >= min_base_height)
        & (torch.abs(root_pos[:, 1]) <= max_abs_y)
        & (gravity_xy[:, 0] < max_pitch_projected)
        & (gravity_xy[:, 1] < max_roll_projected)
        & (torch.abs(yaw) < max_yaw)
        & no_trunk_contact
    )


def stair_handoff_success_reward(
    env,
    target_x: float,
    max_x: float | None = None,
    min_base_height: float = 0.27,
    max_abs_y: float = 0.18,
    max_pitch_projected: float = 0.28,
    max_roll_projected: float = 0.22,
    max_yaw: float = 0.25,
    min_steps: int = 12,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sparse reward for reaching a stable handoff pose before the stair policy takes over."""
    return stair_handoff_success(
        env,
        target_x=target_x,
        max_x=max_x,
        min_base_height=min_base_height,
        max_abs_y=max_abs_y,
        max_pitch_projected=max_pitch_projected,
        max_roll_projected=max_roll_projected,
        max_yaw=max_yaw,
        min_steps=min_steps,
        sensor_cfg=sensor_cfg,
        contact_threshold=contact_threshold,
        asset_cfg=asset_cfg,
    ).to(torch.float32)


def stair_handoff_pose_reward(
    env,
    target_x: float,
    target_base_height: float = 0.31,
    x_std: float = 0.22,
    y_std: float = 0.16,
    height_std: float = 0.10,
    yaw_std: float = 0.20,
    pitch_std: float = 0.22,
    roll_std: float = 0.18,
    max_speed: float = 0.38,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense score for approaching the switch point in a centered, upright pose."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])
    x_error = root_pos[:, 0] - target_x
    height_error = root_pos[:, 2] - target_base_height
    pose_score = torch.exp(
        -torch.square(x_error / x_std)
        - torch.square(root_pos[:, 1] / y_std)
        - torch.square(height_error / height_std)
        - torch.square(yaw / yaw_std)
        - torch.square(gravity_xy[:, 0] / pitch_std)
        - torch.square(gravity_xy[:, 1] / roll_std)
    )
    speed_score = torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0, max=max_speed) / max_speed
    return pose_score * (0.35 + 0.65 * speed_score)


def stair_handoff_progress_reward(
    env,
    start_x: float,
    target_x: float,
    max_speed: float = 0.38,
    yaw_allowance: float = 0.12,
    roll_allowance: float = 0.22,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward controlled approach progress while preserving a climbable heading."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])
    active = (root_pos[:, 0] <= target_x + 0.06).to(torch.float32)
    progress = torch.clamp((root_pos[:, 0] - start_x) / max(target_x - start_x, 1.0e-3), min=0.0, max=1.0)
    speed = torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0, max=max_speed) / max_speed
    yaw_gate = torch.exp(-torch.square(torch.clamp(torch.abs(yaw) - yaw_allowance, min=0.0) / 0.20))
    roll_gate = torch.exp(-torch.square(torch.clamp(gravity_xy[:, 1] - roll_allowance, min=0.0) / 0.18))
    return active * (0.6 * progress + 0.4 * speed) * yaw_gate * roll_gate


def stair_handoff_overshoot_penalty(
    env,
    first_riser_x: float,
    margin: float = -0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize driving the trunk into or beyond the riser before a valid handoff."""
    asset = env.scene[asset_cfg.name]
    root_x = asset.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    return torch.sigmoid(28.0 * (root_x - (first_riser_x + margin)))


def stair_handoff_overshoot(
    env,
    overshoot_x: float,
    grace_time_s: float = 0.6,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate approach episodes that pass the intended handoff zone."""
    asset = env.scene[asset_cfg.name]
    root_x = asset.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    past_grace = env.episode_length_buf.to(torch.float32) * env.step_dt > grace_time_s
    return past_grace & (root_x > overshoot_x)


def stair_fall(
    env,
    min_base_height: float = 0.22,
    max_lateral_offset: float = 1.15,
    max_pitch_projected: float = 0.88,
    max_roll_projected: float = 0.68,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate if the robot has fallen low or left the useful stair corridor."""
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    gravity_xy = torch.abs(asset.data.projected_gravity_b[:, :2])
    bad_attitude = (gravity_xy[:, 0] > max_pitch_projected) | (gravity_xy[:, 1] > max_roll_projected)
    return (root_pos[:, 2] < min_base_height) | (torch.abs(root_pos[:, 1]) > max_lateral_offset) | bad_attitude


def trunk_contact_failure(
    env,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 5.0,
    grace_time_s: float = 0.4,
) -> torch.Tensor:
    """Terminate episodes where the trunk hits the terrain instead of the feet climbing."""
    contact = torch.any(_foot_contact(env, sensor_cfg, threshold), dim=1)
    past_grace = env.episode_length_buf.to(torch.float32) * env.step_dt > grace_time_s
    return contact & past_grace


def stair_climb_terrain_levels(
    env,
    env_ids,
    target_x: float,
    target_z: float,
    step_height_range: tuple[float, float] | None = None,
    num_steps: int = 3,
    target_base_clearance: float = 0.30,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Advance terrain difficulty on successful climbs and lower it after poor progress."""
    terrain = env.scene.terrain
    if terrain.terrain_origins is None:
        return torch.zeros((), device=env.device)

    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w[env_ids] - env.scene.env_origins[env_ids]
    if step_height_range is None:
        target_height = torch.full_like(root_pos[:, 2], target_z)
    else:
        all_target_heights = float(num_steps) * _terrain_level_step_height(env, step_height_range) + target_base_clearance
        target_height = all_target_heights[env_ids]
    move_up = (root_pos[:, 0] >= target_x) & (root_pos[:, 2] >= target_height)
    move_down = (root_pos[:, 0] < 0.35 * target_x) & (~move_up)
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())
