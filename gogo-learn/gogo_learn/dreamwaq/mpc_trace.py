"""Raw MPC trace loading and replay state reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from .amp_motion import AMP_JOINT_ORDER


@dataclass(frozen=True)
class MPCTrace:
    path: Path
    metadata: dict[str, object]
    time_s: np.ndarray
    base_lin_vel_b: np.ndarray
    base_ang_vel_b: np.ndarray
    base_quat_xyzw: np.ndarray
    base_height: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    foot_pos_body: np.ndarray
    foot_contact: np.ndarray
    safe: np.ndarray
    base_pos_w: np.ndarray | None = None

    @property
    def frame_count(self) -> int:
        return int(self.time_s.shape[0])

    @property
    def frame_dt(self) -> float:
        if self.time_s.shape[0] < 2:
            return 0.0
        diffs = np.diff(self.time_s)
        return float(np.median(diffs))

    @property
    def joint_order(self) -> tuple[str, ...]:
        value = self.metadata.get("joint_order", ())
        return tuple(str(item) for item in value)


@dataclass(frozen=True)
class MPCReplayStates:
    root_pose_w: np.ndarray  # root link pose in world frame, stored as [x, y, z, qx, qy, qz, qw]
    root_velocity_w: np.ndarray  # root CoM velocity in world frame, stored as [vx, vy, vz, wx, wy, wz]


def _normalize_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(quat, axis=-1, keepdims=True).clip(min=1.0e-12)
    return quat / norm


def _quat_rotate_xyzw(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    vec = np.asarray(vec, dtype=np.float64)
    q_xyz = quat[..., :3]
    q_w = quat[..., 3:4]
    uv = np.cross(q_xyz, vec)
    uuv = np.cross(q_xyz, uv)
    return vec + 2.0 * (q_w * uv + uuv)


def load_mpc_trace(path: str | Path) -> MPCTrace:
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"MPC trace must contain one metadata line and at least one sample: {path}")

    metadata_payload = json.loads(lines[0])
    metadata = metadata_payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"first line of MPC trace must contain a metadata object: {path}")
    if metadata.get("schema") != "gogo_a1_mpc_amp_expert/v1":
        raise ValueError(f"unsupported MPC trace schema: {metadata.get('schema')!r}")
    if tuple(metadata.get("joint_order", ())) != AMP_JOINT_ORDER:
        raise ValueError(f"joint order mismatch in {path}")

    samples = [json.loads(line) for line in lines[1:]]
    time_s = np.asarray([sample["t"] for sample in samples], dtype=np.float64)
    if time_s.ndim != 1 or time_s.shape[0] == 0:
        raise ValueError(f"MPC trace has no time samples: {path}")
    if time_s.shape[0] > 1 and not np.all(np.diff(time_s) > 0.0):
        raise ValueError(f"MPC trace timestamps must be strictly increasing: {path}")

    def _array(key: str, *, dtype=np.float64) -> np.ndarray:
        return np.asarray([sample[key] for sample in samples], dtype=dtype)

    joint_pos = _array("joint_pos")
    joint_vel = _array("joint_vel")
    base_lin_vel_b = _array("base_lin_vel_b")
    base_ang_vel_b = _array("base_ang_vel_b")
    base_quat_xyzw = _normalize_quat_xyzw(_array("base_quat_xyzw"))
    base_height = np.asarray([sample["base_height"] for sample in samples], dtype=np.float64)
    foot_pos_body = _array("foot_pos_body")
    foot_contact = _array("foot_contact", dtype=np.bool_)
    safe = _array("safe", dtype=np.bool_)
    base_pos_w = None
    if all("base_pos_w" in sample for sample in samples):
        base_pos_w = _array("base_pos_w")

    expected_shapes = {
        "joint_pos": (time_s.shape[0], 12),
        "joint_vel": (time_s.shape[0], 12),
        "base_lin_vel_b": (time_s.shape[0], 3),
        "base_ang_vel_b": (time_s.shape[0], 3),
        "base_quat_xyzw": (time_s.shape[0], 4),
        "foot_pos_body": (time_s.shape[0], 4, 3),
        "foot_contact": (time_s.shape[0], 4),
        "safe": (time_s.shape[0],),
    }
    actual_shapes = {
        "joint_pos": joint_pos.shape,
        "joint_vel": joint_vel.shape,
        "base_lin_vel_b": base_lin_vel_b.shape,
        "base_ang_vel_b": base_ang_vel_b.shape,
        "base_quat_xyzw": base_quat_xyzw.shape,
        "foot_pos_body": foot_pos_body.shape,
        "foot_contact": foot_contact.shape,
        "safe": safe.shape,
    }
    if base_pos_w is not None:
        expected_shapes["base_pos_w"] = (time_s.shape[0], 3)
        actual_shapes["base_pos_w"] = base_pos_w.shape
    if actual_shapes != expected_shapes:
        raise ValueError(f"MPC trace sample shapes do not match the playback contract: {actual_shapes}")
    if not all(
        np.isfinite(array).all()
        for array in (joint_pos, joint_vel, base_lin_vel_b, base_ang_vel_b, base_quat_xyzw, base_height, foot_pos_body)
    ):
        raise ValueError(f"MPC trace contains non-finite values: {path}")

    return MPCTrace(
        path=path,
        metadata=metadata,
        time_s=time_s,
        base_lin_vel_b=base_lin_vel_b,
        base_ang_vel_b=base_ang_vel_b,
        base_quat_xyzw=base_quat_xyzw,
        base_height=base_height,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        foot_pos_body=foot_pos_body,
        foot_contact=foot_contact,
        safe=safe,
        base_pos_w=base_pos_w,
    )


def build_replay_states(trace: MPCTrace, *, origin: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> MPCReplayStates:
    if trace.frame_count == 0:
        raise ValueError("MPC trace must contain at least one frame")

    quat = _normalize_quat_xyzw(trace.base_quat_xyzw)
    lin_vel_w = _quat_rotate_xyzw(quat, trace.base_lin_vel_b)
    ang_vel_w = _quat_rotate_xyzw(quat, trace.base_ang_vel_b)

    if trace.base_pos_w is not None:
        root_pos_w = np.asarray(trace.base_pos_w, dtype=np.float64).copy()
        root_pos_w += np.asarray(origin, dtype=np.float64)
    else:
        root_pos_w = np.zeros((trace.frame_count, 3), dtype=np.float64)
        root_pos_w[0] = np.asarray(origin, dtype=np.float64)
        root_pos_w[0, 2] = float(origin[2] + trace.base_height[0])
        for index in range(1, trace.frame_count):
            dt = float(trace.time_s[index] - trace.time_s[index - 1])
            root_pos_w[index] = root_pos_w[index - 1]
            root_pos_w[index, :2] += 0.5 * (lin_vel_w[index - 1, :2] + lin_vel_w[index, :2]) * dt
            root_pos_w[index, 2] = float(origin[2] + trace.base_height[index])

    root_pose_w = np.concatenate((root_pos_w, quat), axis=1)
    root_velocity_w = np.concatenate((lin_vel_w, ang_vel_w), axis=1)
    if not np.isfinite(root_pose_w).all() or not np.isfinite(root_velocity_w).all():
        raise ValueError(f"reconstructed replay states contain non-finite values: {trace.path}")
    return MPCReplayStates(root_pose_w=root_pose_w, root_velocity_w=root_velocity_w)


__all__ = [
    "MPCReplayStates",
    "MPCTrace",
    "build_replay_states",
    "load_mpc_trace",
]
