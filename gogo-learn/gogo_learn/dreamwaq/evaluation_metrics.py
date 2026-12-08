"""DreamWaQ 足端载荷与全身质心的纯张量评估指标。"""

from __future__ import annotations

import torch


FEET_ORDER = ("FL", "FR", "RL", "RR")


def configure_fixed_velocity_command(cfg, command: tuple[float, float, float]) -> None:
    """Keep reset/step command updates consistent with fixed-command inference."""
    if hasattr(cfg, "class_type"):
        from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand

        # Categorical training samplers require nonzero intervals and can zero axes.
        # Uniform sampling from equal endpoints preserves the evaluation command.
        cfg.class_type = UniformVelocityCommand
    cfg.heading_command = False
    cfg.rel_heading_envs = 0.0
    cfg.rel_standing_envs = 0.0
    cfg.resampling_time_range = (1.0e9, 1.0e9)
    cfg.ranges.lin_vel_x = (command[0], command[0])
    cfg.ranges.lin_vel_y = (command[1], command[1])
    cfg.ranges.ang_vel_z = (command[2], command[2])


def body_tracking_velocity(linear_b: torch.Tensor, angular_b: torch.Tensor) -> torch.Tensor:
    """Return body [vx, vy, wz]; vertical linear velocity is not a yaw rate."""
    return torch.cat((linear_b[..., :2], angular_b[..., 2:3]), dim=-1)


def masked_yaw_drift(yaw: torch.Tensor, valid_samples: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate wrapped adjacent differences, excluding reset and window boundaries."""
    if yaw.ndim != 2 or yaw.shape != valid_samples.shape:
        raise ValueError("yaw and valid_samples must both have shape (steps, envs)")
    valid_pairs = valid_samples[1:] & valid_samples[:-1]
    delta = yaw[1:] - yaw[:-1]
    delta = torch.atan2(torch.sin(delta), torch.cos(delta))
    drift = torch.where(valid_pairs, delta, torch.zeros_like(delta)).sum(dim=0)
    return drift, valid_pairs.any(dim=0)


def locomotion_window_diagnostics(
    tracking_velocity: torch.Tensor,
    angular_velocity_b: torch.Tensor,
    root_rpy: torch.Tensor,
    first_episode_valid: torch.Tensor,
    *,
    step_dt: float,
    warmup_steps: int = 0,
) -> dict:
    """Measure a post-warmup window without hiding opposite drift across environments."""
    if not 0 <= warmup_steps < tracking_velocity.shape[0] or step_dt <= 0.0:
        raise ValueError("warmup_steps must be within the rollout and step_dt must be positive")
    if (tracking_velocity.shape != angular_velocity_b.shape or tracking_velocity.shape != root_rpy.shape
            or tracking_velocity.shape != (*first_episode_valid.shape, 3)):
        raise ValueError("velocity/rpy must have shape (steps, envs, 3), matching the valid mask")
    valid = first_episode_valid.clone()
    valid[:warmup_steps] = False
    yaw_delta, has_yaw = masked_yaw_drift(root_rpy[..., 2], valid)
    yaw_pairs = valid[1:] & valid[:-1]
    signed_rpy = torch.atan2(torch.sin(root_rpy), torch.cos(root_rpy))

    def mean(values: torch.Tensor) -> float | None:
        return float(values.mean().item()) if values.numel() else None

    def rms(values: torch.Tensor) -> float | None:
        return float(values.square().mean().sqrt().item()) if values.numel() else None

    selected = tracking_velocity[valid]
    selected_rpy = signed_rpy[valid]
    selected_angular = angular_velocity_b[valid]
    per_env = []
    for env_id in range(valid.shape[1]):
        env_mask = valid[:, env_id]
        env_velocity = tracking_velocity[:, env_id][env_mask]
        per_env.append({
            "env": env_id,
            "sample_count": int(env_mask.sum().item()),
            "sample_duration_s": float(env_mask.sum().item()) * step_dt,
            "yaw_duration_s": float(yaw_pairs[:, env_id].sum().item()) * step_dt,
            "base_vx_mean_m_s": mean(env_velocity[:, 0]),
            "base_vy_mean_m_s": mean(env_velocity[:, 1]),
            "base_wz_mean_rad_s": mean(env_velocity[:, 2]),
            "yaw_delta_rad": float(yaw_delta[env_id].item()) if bool(has_yaw[env_id]) else None,
        })
    return {
        "sample_scope": "first_episode_after_warmup",
        "warmup_steps": warmup_steps,
        "warmup_s": warmup_steps * step_dt,
        "sample_count": int(valid.sum().item()),
        "base_vx_mean_m_s": mean(selected[:, 0]),
        "base_vy_mean_m_s": mean(selected[:, 1]),
        "base_vy_rms_m_s": rms(selected[:, 1]),
        "base_wz_mean_rad_s": mean(selected[:, 2]),
        "base_wz_rms_rad_s": rms(selected[:, 2]),
        "base_roll_abs_mean_rad": mean(selected_rpy[:, 0].abs()),
        "base_pitch_abs_mean_rad": mean(selected_rpy[:, 1].abs()),
        "base_roll_rate_rms_rad_s": rms(selected_angular[:, 0]),
        "base_pitch_rate_rms_rad_s": rms(selected_angular[:, 1]),
        "yaw_delta_mean_rad": mean(yaw_delta[has_yaw]),
        "yaw_delta_abs_mean_rad": mean(yaw_delta[has_yaw].abs()),
        "per_env": per_env,
    }


def foot_contact_gait_diagnostics(
    vertical_loads: torch.Tensor,
    valid_samples: torch.Tensor,
    *,
    step_dt: float,
    warmup_steps: int = 0,
    contact_threshold_n: float = 5.0,
) -> dict:
    """Describe contact rhythm in canonical FL/FR/RL/RR order, excluding resets."""
    if (vertical_loads.shape != (*valid_samples.shape, 4) or valid_samples.ndim != 2
            or step_dt <= 0 or not 0 <= warmup_steps < valid_samples.shape[0]):
        raise ValueError("loads must be (steps, envs, 4), with a matching mask and valid time window")
    valid = valid_samples.clone()
    valid[:warmup_steps] = False
    contact = vertical_loads > contact_threshold_n
    selected = contact[valid]
    pairs = valid[1:] & valid[:-1]
    duration = float(pairs.sum().item()) * step_dt
    touchdowns = contact[1:] & ~contact[:-1] & pairs.unsqueeze(-1)
    return {
        "feet_order": list(FEET_ORDER),
        "sample_count": int(valid.sum().item()),
        "contact_threshold_n": contact_threshold_n,
        "duty_factor": selected.float().mean(dim=0).tolist() if selected.numel() else None,
        "touchdown_frequency_hz": (
            (touchdowns.sum(dim=(0, 1)).float() / duration).tolist() if duration > 0 else None
        ),
        "contact_pair_agreement": {
            f"{FEET_ORDER[i]}_{FEET_ORDER[j]}": float((selected[:, i] == selected[:, j]).float().mean().item())
            for i in range(4) for j in range(i + 1, 4)
        } if selected.numel() else None,
    }


def first_episode_valid_mask(dones: torch.Tensor) -> torch.Tensor:
    """返回首次终止帧之前的样本掩码，终止帧及自动重置后的样本均无效。"""
    if dones.ndim != 2:
        raise ValueError(f"dones must have shape (steps, envs), got {tuple(dones.shape)}")
    return torch.cumsum(dones.to(dtype=torch.int64), dim=0) == 0


def first_episode_body_displacement(
    world_velocity_xy: torch.Tensor,
    valid_samples: torch.Tensor,
    *,
    step_dt: float,
    initial_yaw: torch.Tensor,
) -> torch.Tensor:
    """积分每个环境首次 episode 的世界速度，并旋转到其初始机身朝向。"""
    if world_velocity_xy.ndim != 3 or world_velocity_xy.shape[-1] != 2:
        raise ValueError(
            "world_velocity_xy must have shape (steps, envs, 2), "
            f"got {tuple(world_velocity_xy.shape)}"
        )
    if valid_samples.shape != world_velocity_xy.shape[:2]:
        raise ValueError(
            "valid_samples must match the step/env dimensions of world_velocity_xy, "
            f"got {tuple(valid_samples.shape)}"
        )
    if initial_yaw.shape != world_velocity_xy.shape[1:2]:
        raise ValueError(
            f"initial_yaw must have shape ({world_velocity_xy.shape[1]},), got {tuple(initial_yaw.shape)}"
        )
    if step_dt <= 0.0:
        raise ValueError("step_dt must be positive")
    masked_velocity = torch.where(valid_samples.unsqueeze(-1), world_velocity_xy, torch.zeros_like(world_velocity_xy))
    displacement_w = masked_velocity.sum(dim=0) * float(step_dt)
    cos_yaw = torch.cos(initial_yaw)
    sin_yaw = torch.sin(initial_yaw)
    return torch.stack(
        (
            cos_yaw * displacement_w[:, 0] + sin_yaw * displacement_w[:, 1],
            -sin_yaw * displacement_w[:, 0] + cos_yaw * displacement_w[:, 1],
        ),
        dim=-1,
    )


def vertical_foot_loads(net_forces_w: torch.Tensor) -> torch.Tensor:
    """按 FL、FR、RL、RR 顺序返回非负的世界坐标竖直足端载荷，单位为 N。"""
    return net_forces_w[..., 2].clamp(min=0.0)


def load_fractions(
    vertical_loads: torch.Tensor,
    *,
    min_total_load: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 front、rear、left、right 载荷占比以及支撑有效掩码。"""
    total_load = vertical_loads.sum(dim=-1)
    valid = total_load > min_total_load
    safe_total = torch.where(valid, total_load, torch.ones_like(total_load))
    front = vertical_loads[..., 0] + vertical_loads[..., 1]
    rear = vertical_loads[..., 2] + vertical_loads[..., 3]
    left = vertical_loads[..., 0] + vertical_loads[..., 2]
    right = vertical_loads[..., 1] + vertical_loads[..., 3]
    fractions = torch.stack((front, rear, left, right), dim=-1) / safe_total.unsqueeze(-1)
    return fractions, valid


def valid_load_fraction_mean(
    load_fraction_values: torch.Tensor,
    valid_support: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """仅使用有效支撑样本计算四向载荷占比均值，并返回是否存在有效样本。"""
    return masked_tensor_mean(load_fraction_values, valid_support)


def masked_tensor_mean(values: torch.Tensor, valid_samples: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """排除无效样本后对样本维求均值，并返回是否存在有效样本。"""
    feature_dims = values.ndim - valid_samples.ndim
    expanded_valid = valid_samples.reshape(valid_samples.shape + (1,) * feature_dims)
    masked_values = torch.where(expanded_valid, values, torch.zeros_like(values))
    valid_count = valid_samples.sum().to(dtype=values.dtype)
    sample_dims = tuple(range(valid_samples.ndim))
    mean = masked_values.sum(dim=sample_dims) / valid_count.clamp(min=1.0)
    return mean, valid_count > 0.0


def validate_body_masses(body_masses: torch.Tensor) -> None:
    """确认每个刚体质量均为有限正数，否则抛出明确错误。"""
    masses_valid = torch.isfinite(body_masses).all() & (body_masses > 0.0).all()
    if not bool(masses_valid.item()):
        raise ValueError("body_masses must contain only finite positive values")


def whole_body_com(
    body_com_pos_w: torch.Tensor,
    body_masses: torch.Tensor,
    *,
    validate_masses: bool = True,
) -> torch.Tensor:
    """使用每个环境的实际刚体质量计算全身质量加权质心。"""
    if validate_masses:
        validate_body_masses(body_masses)
    total_mass = body_masses.sum(dim=-1)
    weighted_position = (body_com_pos_w * body_masses.unsqueeze(-1)).sum(dim=-2)
    return weighted_position / total_mass.unsqueeze(-1)


def load_weighted_support_center_xy(
    foot_pos_w: torch.Tensor,
    vertical_loads: torch.Tensor,
    *,
    min_total_load: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """用四脚世界坐标 xy 与竖直载荷计算载荷中心，并返回支撑有效掩码。"""
    total_load = vertical_loads.sum(dim=-1)
    valid = total_load > min_total_load
    safe_total = torch.where(valid, total_load, torch.ones_like(total_load))
    weighted_xy = (foot_pos_w[..., :2] * vertical_loads.unsqueeze(-1)).sum(dim=-2)
    support_center_xy = weighted_xy / safe_total.unsqueeze(-1)
    return support_center_xy, valid


def com_to_support_center_body_xy(
    whole_body_com_w: torch.Tensor,
    support_center_xy_w: torch.Tensor,
    root_quat_w: torch.Tensor,
) -> torch.Tensor:
    """将 CoM 相对支撑中心的 xy 偏移从世界坐标旋转到机身 yaw 坐标。"""
    w, x, y, z = root_quat_w.unbind(dim=-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    offset_w = whole_body_com_w[..., :2] - support_center_xy_w
    forward = cos_yaw * offset_w[..., 0] + sin_yaw * offset_w[..., 1]
    left = -sin_yaw * offset_w[..., 0] + cos_yaw * offset_w[..., 1]
    return torch.stack((forward, left), dim=-1)


def foot_stance_widths_body_yaw(
    foot_pos_w: torch.Tensor,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return front/rear lateral widths and a centerline-crossing mask in FL/FR/RL/RR order."""
    if foot_pos_w.ndim != 3 or foot_pos_w.shape[1:] != (4, 3):
        raise ValueError(f"foot_pos_w must have shape (N, 4, 3), got {tuple(foot_pos_w.shape)}")
    w, x, y, z = root_quat_w.unbind(dim=-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))
    offset = foot_pos_w[..., :2] - root_pos_w[:, None, :2]
    lateral = -torch.sin(yaw)[:, None] * offset[..., 0] + torch.cos(yaw)[:, None] * offset[..., 1]
    front_width = lateral[:, 0] - lateral[:, 1]
    rear_width = lateral[:, 2] - lateral[:, 3]
    crossed = (lateral[:, 0] <= 0.0) | (lateral[:, 2] <= 0.0) | (lateral[:, 1] >= 0.0) | (lateral[:, 3] >= 0.0)
    return front_width, rear_width, crossed


__all__ = [
    "FEET_ORDER",
    "body_tracking_velocity",
    "com_to_support_center_body_xy",
    "configure_fixed_velocity_command",
    "first_episode_body_displacement",
    "first_episode_valid_mask",
    "foot_stance_widths_body_yaw",
    "foot_contact_gait_diagnostics",
    "load_fractions",
    "load_weighted_support_center_xy",
    "locomotion_window_diagnostics",
    "masked_tensor_mean",
    "masked_yaw_drift",
    "valid_load_fraction_mean",
    "validate_body_masses",
    "vertical_foot_loads",
    "whole_body_com",
]
