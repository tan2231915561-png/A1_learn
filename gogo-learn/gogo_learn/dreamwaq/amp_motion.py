"""A1 AMP 参考动作的读取、重定向和时间重采样。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np


AMP_JOINT_ORDER = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
)

SOURCE_DEFAULT_JOINT_POS = np.array([0.0, 0.9, -1.8] * 4, dtype=np.float64)
TARGET_DEFAULT_JOINT_POS = np.array(
    [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5],
    dtype=np.float64,
)


@dataclass(frozen=True)
class AMPMotion:
    name: str
    style: str
    fps: float
    joint_names: tuple[str, ...]
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    root_pos: np.ndarray
    root_quat_xyzw: np.ndarray
    base_lin_vel: np.ndarray
    base_ang_vel: np.ndarray

    @property
    def duration_s(self) -> float:
        return max(0, self.joint_pos.shape[0] - 1) / float(self.fps)


def _reorder_leg_blocks(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] != 12:
        raise ValueError(f"leg block data must have shape (N, 12), got {values.shape}")
    return np.concatenate((values[:, 3:6], values[:, 0:3], values[:, 9:12], values[:, 6:9]), axis=1)


def retarget_joint_positions(
    joint_pos: np.ndarray,
    source_default: np.ndarray = SOURCE_DEFAULT_JOINT_POS,
    target_default: np.ndarray = TARGET_DEFAULT_JOINT_POS,
) -> np.ndarray:
    joint_pos = np.asarray(joint_pos, dtype=np.float64)
    source_default = np.asarray(source_default, dtype=np.float64)
    target_default = np.asarray(target_default, dtype=np.float64)
    if joint_pos.ndim != 2 or joint_pos.shape[1] != 12:
        raise ValueError(f"joint_pos must have shape (N, 12), got {joint_pos.shape}")
    if source_default.shape != (12,) or target_default.shape != (12,):
        raise ValueError("source_default and target_default must both contain 12 values")
    return target_default[None, :] + (joint_pos - source_default[None, :])


def load_legacy_motion(path: str | Path, *, style: str) -> AMPMotion:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    frames = np.asarray(payload.get("Frames"), dtype=np.float64)
    if frames.ndim != 2 or frames.shape[1] != 61:
        raise ValueError(f"legacy AMP Frames must have 61 columns, got {frames.shape}")
    if frames.shape[0] < 2:
        raise ValueError("legacy AMP motion must contain at least two frames")
    frame_duration = float(payload.get("FrameDuration", 0.0))
    if not np.isfinite(frame_duration) or frame_duration <= 0.0:
        raise ValueError(f"FrameDuration must be positive and finite, got {frame_duration}")

    return AMPMotion(
        name=path.stem,
        style=str(style),
        fps=1.0 / frame_duration,
        joint_names=AMP_JOINT_ORDER,
        joint_pos=_reorder_leg_blocks(frames[:, 7:19]),
        joint_vel=_reorder_leg_blocks(frames[:, 37:49]),
        root_pos=frames[:, 0:3].copy(),
        root_quat_xyzw=frames[:, 3:7].copy(),
        base_lin_vel=frames[:, 31:34].copy(),
        base_ang_vel=frames[:, 34:37].copy(),
    )


def _interp(values: np.ndarray, source_t: np.ndarray, target_source_t: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.interp(target_source_t, source_t, values[:, column]) for column in range(values.shape[1])],
        axis=1,
    )


def convert_legacy_motion(
    path: str | Path,
    *,
    style: str,
    target_fps: float = 50.0,
    target_planar_speed: float | None = None,
) -> AMPMotion:
    if not np.isfinite(target_fps) or target_fps <= 0.0:
        raise ValueError(f"target_fps must be positive and finite, got {target_fps}")
    source = load_legacy_motion(path, style=style)
    source_duration = source.duration_s
    source_t = np.linspace(0.0, source_duration, source.joint_pos.shape[0])

    time_scale = 1.0
    if target_planar_speed is not None:
        if not np.isfinite(target_planar_speed) or target_planar_speed <= 0.0:
            raise ValueError("target_planar_speed must be positive and finite")
        source_speed = float(np.linalg.norm(source.base_lin_vel[:, :2], axis=1).mean())
        if source_speed <= 1.0e-6:
            raise ValueError("cannot time-scale a motion with zero planar speed")
        time_scale = source_speed / float(target_planar_speed)

    target_duration = source_duration * time_scale
    target_count = max(2, int(round(target_duration * target_fps)) + 1)
    target_t = np.linspace(0.0, target_duration, target_count)
    target_source_t = target_t / time_scale

    joint_pos = retarget_joint_positions(_interp(source.joint_pos, source_t, target_source_t))
    root_pos = _interp(source.root_pos, source_t, target_source_t)
    root_quat = _interp(source.root_quat_xyzw, source_t, target_source_t)
    root_quat /= np.linalg.norm(root_quat, axis=1, keepdims=True).clip(min=1.0e-12)
    base_lin_vel = _interp(source.base_lin_vel, source_t, target_source_t) / time_scale
    base_ang_vel = _interp(source.base_ang_vel, source_t, target_source_t) / time_scale
    joint_vel = np.gradient(joint_pos, 1.0 / target_fps, axis=0, edge_order=1)

    arrays = (joint_pos, joint_vel, root_pos, root_quat, base_lin_vel, base_ang_vel)
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError(f"converted AMP motion contains non-finite values: {path}")

    return AMPMotion(
        name=Path(path).stem,
        style=str(style),
        fps=float(target_fps),
        joint_names=AMP_JOINT_ORDER,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        root_pos=root_pos,
        root_quat_xyzw=root_quat,
        base_lin_vel=base_lin_vel,
        base_ang_vel=base_ang_vel,
    )


def audit_foot_kinematics(
    foot_pos_body: np.ndarray,
    *,
    root_height: np.ndarray,
    reference_front_width: float,
    reference_rear_width: float,
    min_width_ratio: float = 0.70,
    max_cross_fraction: float = 0.001,
    min_ground_height: float = -0.015,
    max_below_ground_fraction: float = 0.001,
) -> dict[str, float | bool]:
    foot_pos_body = np.asarray(foot_pos_body, dtype=np.float64)
    root_height = np.asarray(root_height, dtype=np.float64)
    if foot_pos_body.ndim != 3 or foot_pos_body.shape[1:] != (4, 3):
        raise ValueError(f"foot_pos_body must have shape (N, 4, 3), got {foot_pos_body.shape}")
    if root_height.shape != (foot_pos_body.shape[0],):
        raise ValueError(f"root_height must have shape ({foot_pos_body.shape[0]},), got {root_height.shape}")
    if not np.isfinite(foot_pos_body).all() or not np.isfinite(root_height).all():
        raise ValueError("foot kinematics contain non-finite values")

    lateral = foot_pos_body[:, :, 1]
    front_width = lateral[:, 0] - lateral[:, 1]
    rear_width = lateral[:, 2] - lateral[:, 3]
    crossed_frame = (
        (lateral[:, 0] <= 0.0)
        | (lateral[:, 2] <= 0.0)
        | (lateral[:, 1] >= 0.0)
        | (lateral[:, 3] >= 0.0)
    )
    foot_height_w = root_height[:, None] + foot_pos_body[:, :, 2]
    front_p05 = float(np.quantile(front_width, 0.05))
    rear_p05 = float(np.quantile(rear_width, 0.05))
    cross_fraction = float(crossed_frame.mean())
    below_ground_fraction = float((foot_height_w < float(min_ground_height)).mean())
    passed = (
        front_p05 >= float(reference_front_width) * float(min_width_ratio)
        and rear_p05 >= float(reference_rear_width) * float(min_width_ratio)
        and cross_fraction <= float(max_cross_fraction)
        and below_ground_fraction <= float(max_below_ground_fraction)
    )
    return {
        "passed": bool(passed),
        "front_width_mean": float(front_width.mean()),
        "front_width_p05": front_p05,
        "rear_width_mean": float(rear_width.mean()),
        "rear_width_p05": rear_p05,
        "cross_fraction": cross_fraction,
        "minimum_foot_height_w": float(foot_height_w.min()),
        "below_ground_fraction": below_ground_fraction,
    }


__all__ = [
    "AMP_JOINT_ORDER",
    "AMPMotion",
    "SOURCE_DEFAULT_JOINT_POS",
    "TARGET_DEFAULT_JOINT_POS",
    "audit_foot_kinematics",
    "convert_legacy_motion",
    "load_legacy_motion",
    "retarget_joint_positions",
]
