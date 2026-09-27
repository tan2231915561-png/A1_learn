"""专家状态初始化的纯数据校验与平地适配工具。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ExpertResetFrame:
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    root_pos: np.ndarray
    root_quat_xyzw: np.ndarray
    base_lin_vel: np.ndarray
    base_ang_vel: np.ndarray
    foot_pos_body: np.ndarray
    foot_contact: np.ndarray


def _finite(name: str, value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def validate_expert_reset_frame(frame: ExpertResetFrame, *, min_support_feet: int = 2) -> ExpertResetFrame:
    """Validate one frame before writing it into an IsaacLab articulation."""

    normalized = ExpertResetFrame(
        joint_pos=_finite("joint_pos", frame.joint_pos, (12,)),
        joint_vel=_finite("joint_vel", frame.joint_vel, (12,)),
        root_pos=_finite("root_pos", frame.root_pos, (3,)),
        root_quat_xyzw=_finite("root_quat_xyzw", frame.root_quat_xyzw, (4,)),
        base_lin_vel=_finite("base_lin_vel", frame.base_lin_vel, (3,)),
        base_ang_vel=_finite("base_ang_vel", frame.base_ang_vel, (3,)),
        foot_pos_body=_finite("foot_pos_body", frame.foot_pos_body, (4, 3)),
        foot_contact=np.asarray(frame.foot_contact, dtype=bool),
    )
    if normalized.foot_contact.shape != (4,):
        raise ValueError(f"foot_contact must have shape (4,), got {normalized.foot_contact.shape}")
    if int(normalized.foot_contact.sum()) < int(min_support_feet):
        raise ValueError("expert reset frame does not have enough support feet")
    quat_norm = float(np.linalg.norm(normalized.root_quat_xyzw))
    if quat_norm < 1.0e-6:
        raise ValueError("root_quat_xyzw cannot be zero")
    return normalized


def recompute_flat_root_height(
    root_pos: np.ndarray,
    *,
    terrain_height: float = 0.0,
) -> np.ndarray:
    """Re-anchor root z to the flat terrain height while preserving x/y."""

    result = _finite("root_pos", root_pos, (3,)).copy()
    if not np.isfinite(float(terrain_height)):
        raise ValueError("terrain_height must be finite")
    result[2] = float(terrain_height) + float(root_pos[2])
    return result


def recenter_flat_root_position(root_pos: np.ndarray) -> np.ndarray:
    """Discard trajectory-world x/y and keep the expert frame at the env origin."""

    result = _finite("root_pos", root_pos, (3,)).copy()
    result[:2] = 0.0
    return result


def adapt_flat_orientation(root_quat_xyzw: np.ndarray) -> np.ndarray:
    """Flat terrain has an upright normal; preserve the expert orientation."""

    quat = _finite("root_quat_xyzw", root_quat_xyzw, (4,)).copy()
    norm = float(np.linalg.norm(quat))
    if norm < 1.0e-6:
        raise ValueError("root_quat_xyzw cannot be zero")
    return quat / norm


def sample_expert_reset_env_ids(
    env_ids: torch.Tensor,
    probability: float,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select reset environments that should start from an expert frame."""

    probability = float(probability)
    if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"expert reset probability must be in [0, 1], got {probability!r}")
    if env_ids.ndim != 1:
        raise ValueError(f"env_ids must be one-dimensional, got shape {tuple(env_ids.shape)}")
    if probability <= 0.0:
        return env_ids[:0]
    if probability >= 1.0:
        return env_ids
    mask = torch.rand(env_ids.shape, device=env_ids.device, generator=generator) < probability
    return env_ids[mask]


def check_flat_foot_support(
    root_pos: np.ndarray,
    foot_pos_body: np.ndarray,
    foot_contact: np.ndarray,
    *,
    min_support_feet: int = 2,
    contact_height_tolerance: float = 0.06,
    swing_clearance: float = 0.015,
) -> bool:
    """Check contact and swing-foot geometry against a flat z=0 plane."""

    root = _finite("root_pos", root_pos, (3,))
    feet = _finite("foot_pos_body", foot_pos_body, (4, 3))
    contacts = np.asarray(foot_contact, dtype=bool)
    if contacts.shape != (4,):
        raise ValueError("foot_contact must have shape (4,)")
    if int(contacts.sum()) < int(min_support_feet):
        return False
    foot_world_z = float(root[2]) + feet[:, 2]
    contact_ok = np.abs(foot_world_z[contacts]) <= float(contact_height_tolerance)
    swing_ok = foot_world_z[~contacts] >= float(swing_clearance)
    return bool(contact_ok.all() and swing_ok.all())


__all__ = [
    "ExpertResetFrame",
    "adapt_flat_orientation",
    "check_flat_foot_support",
    "recenter_flat_root_position",
    "recompute_flat_root_height",
    "sample_expert_reset_env_ids",
    "validate_expert_reset_frame",
]
