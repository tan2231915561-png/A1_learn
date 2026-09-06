"""DreamWaQ 足端载荷与全身质心的纯张量评估指标。"""

from __future__ import annotations

import torch


FEET_ORDER = ("FL", "FR", "RL", "RR")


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
    "com_to_support_center_body_xy",
    "first_episode_body_displacement",
    "first_episode_valid_mask",
    "foot_stance_widths_body_yaw",
    "load_fractions",
    "load_weighted_support_center_xy",
    "masked_tensor_mean",
    "valid_load_fraction_mean",
    "validate_body_masses",
    "vertical_foot_loads",
    "whole_body_com",
]
