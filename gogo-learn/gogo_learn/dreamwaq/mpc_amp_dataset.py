"""Pure CSV and NumPy helpers for the A1 MPC to DreamWaQ AMP contract."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


AMP_STATE_DIM = 31
AMP_TRANSITION_DIM = 62
AMP_JOINT_ORDER = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)
SOURCE_JOINT_INDICES = np.array([0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11], dtype=np.int64)
SOURCE_FOOT_INDICES = np.array([0, 1, 2, 3], dtype=np.int64)

_BASE_COLUMNS = (
    "time", "base_px", "base_py", "base_pz", "base_yaw", "base_pitch", "base_roll",
    "base_actual_px", "base_actual_py", "base_actual_pz",
    "base_actual_yaw", "base_actual_pitch", "base_actual_roll", "actual_state_valid",
    "root_lin_vel_bx", "root_lin_vel_by", "root_lin_vel_bz",
    "root_ang_vel_bx", "root_ang_vel_by", "root_ang_vel_bz",
    "cmd_vx", "cmd_vy", "cmd_wz",
)
REQUIRED_CSV_COLUMNS = (
    *_BASE_COLUMNS,
    *(f"q{i}" for i in range(12)),
    *(f"dq{i}" for i in range(12)),
    *(f"q_actual{i}" for i in range(12)),
    *(f"dq_actual{i}" for i in range(12)),
    *(f"contact{i}" for i in range(4)),
    *(f"tau{i}" for i in range(12)),
    "gait_name",
)


def _finite_array(value: Any, *, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def pack_mpc_amp_state(record: Mapping[str, Any]) -> np.ndarray:
    """Pack one record in the exact DreamWaQ 31D AMP order."""

    joint_pos = _finite_array(record["joint_pos"], shape=(12,), name="joint_pos")
    base_lin_vel = _finite_array(record["base_lin_vel_b"], shape=(3,), name="base_lin_vel_b")
    base_ang_vel = _finite_array(record["base_ang_vel_b"], shape=(3,), name="base_ang_vel_b")
    joint_vel = _finite_array(record["joint_vel"], shape=(12,), name="joint_vel")
    base_height = np.asarray(record["base_height"], dtype=np.float32)
    if base_height.ndim != 0:
        raise ValueError(f"base_height must be scalar, got {base_height.shape}")
    if not np.isfinite(base_height):
        raise ValueError("base_height must be finite")
    state = np.concatenate(
        (joint_pos, base_lin_vel, base_ang_vel, joint_vel, np.asarray([base_height], dtype=np.float32))
    )
    if state.shape != (AMP_STATE_DIM,):
        raise ValueError(f"AMP state must have shape ({AMP_STATE_DIM},), got {state.shape}")
    return state


def build_transitions(states: np.ndarray) -> np.ndarray:
    """Build adjacent-frame 62D transitions within one source sequence."""

    states = np.asarray(states, dtype=np.float32)
    if states.ndim != 2 or states.shape[1] != AMP_STATE_DIM:
        raise ValueError(f"states must have shape (N, {AMP_STATE_DIM}), got {states.shape}")
    if not np.isfinite(states).all():
        raise ValueError("states must contain only finite values")
    return np.concatenate((states[:-1], states[1:]), axis=1).reshape(-1, AMP_TRANSITION_DIM)


def validate_times(times: np.ndarray) -> None:
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or times.shape[0] < 2:
        raise ValueError("timestamps must contain at least two values")
    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0.0):
        raise ValueError("timestamps must be finite and strictly increasing")


def _rpy_to_quaternion_xyzw(yaw: np.ndarray, pitch: np.ndarray, roll: np.ndarray) -> np.ndarray:
    half_yaw = yaw * 0.5
    half_pitch = pitch * 0.5
    half_roll = roll * 0.5
    cy, sy = np.cos(half_yaw), np.sin(half_yaw)
    cp, sp = np.cos(half_pitch), np.sin(half_pitch)
    cr, sr = np.cos(half_roll), np.sin(half_roll)
    quaternion = np.stack(
        (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ),
        axis=1,
    ).astype(np.float32)
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True).clip(min=1.0e-8)
    return quaternion


def _read_float(row: Mapping[str, str], name: str, line_number: int) -> float:
    try:
        value = float(row[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid numeric value for {name} at CSV line {line_number}") from exc
    if not np.isfinite(value):
        raise ValueError(f"non-finite value for {name} at CSV line {line_number}")
    return value


def load_mpc_csv(path: str | Path) -> dict[str, np.ndarray]:
    """Load one expanded ROS MPC CSV and return DreamWaQ-ordered arrays."""

    path = Path(path)
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        header = tuple(reader.fieldnames or ())
        missing = [name for name in REQUIRED_CSV_COLUMNS if name not in header]
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError(f"{path} must contain at least two frames")

    def matrix(prefix: str, count: int) -> np.ndarray:
        values = [[_read_float(row, f"{prefix}{index}", index + 2) for index in range(count)] for row in rows]
        return np.asarray(values, dtype=np.float32)

    times = np.asarray([_read_float(row, "time", index + 2) for index, row in enumerate(rows)], dtype=np.float64)
    validate_times(times)
    q_ref_source = matrix("q", 12)
    dq_ref_source = matrix("dq", 12)
    q_actual_source = matrix("q_actual", 12)
    dq_actual_source = matrix("dq_actual", 12)
    torque_source = matrix("tau", 12)
    contact_source = matrix("contact", 4)
    base_lin_vel = np.asarray(
        [[_read_float(row, f"root_lin_vel_b{axis}", index + 2) for axis in ("x", "y", "z")] for index, row in enumerate(rows)],
        dtype=np.float32,
    )
    base_ang_vel = np.asarray(
        [[_read_float(row, f"root_ang_vel_b{axis}", index + 2) for axis in ("x", "y", "z")] for index, row in enumerate(rows)],
        dtype=np.float32,
    )
    root_pos_ref = np.asarray(
        [[_read_float(row, f"base_p{axis}", index + 2) for axis in ("x", "y", "z")] for index, row in enumerate(rows)],
        dtype=np.float32,
    )
    root_rpy_ref = np.asarray(
        [[_read_float(row, f"base_{axis}", index + 2) for axis in ("yaw", "pitch", "roll")] for index, row in enumerate(rows)],
        dtype=np.float32,
    )
    root_pos = np.asarray(
        [[_read_float(row, f"base_actual_p{axis}", index + 2) for axis in ("x", "y", "z")] for index, row in enumerate(rows)],
        dtype=np.float32,
    )
    root_rpy = np.asarray(
        [[_read_float(row, f"base_actual_{axis}", index + 2) for axis in ("yaw", "pitch", "roll")] for index, row in enumerate(rows)],
        dtype=np.float32,
    )
    actual_state_valid = np.asarray(
        [_read_float(row, "actual_state_valid", index + 2) for index, row in enumerate(rows)],
        dtype=np.float32,
    )
    if not np.all(actual_state_valid >= 0.5):
        invalid_frame = int(np.flatnonzero(actual_state_valid < 0.5)[0]) + 2
        raise ValueError(f"actual state is invalid at CSV line {invalid_frame}")
    command = np.asarray(
        [[
            _read_float(row, "cmd_vx", index + 2),
            _read_float(row, "cmd_vy", index + 2),
            _read_float(row, "cmd_wz", index + 2),
        ] for index, row in enumerate(rows)],
        dtype=np.float32,
    )
    gait_name = np.asarray([str(row["gait_name"]).strip() or "unknown" for row in rows])

    joint_pos_ref = q_ref_source[:, SOURCE_JOINT_INDICES]
    joint_vel_ref = dq_ref_source[:, SOURCE_JOINT_INDICES]
    joint_pos = q_actual_source[:, SOURCE_JOINT_INDICES]
    joint_vel = dq_actual_source[:, SOURCE_JOINT_INDICES]
    torque = torque_source[:, SOURCE_JOINT_INDICES]
    foot_contact = contact_source[:, SOURCE_FOOT_INDICES] >= 0.5
    base_height_ref = root_pos_ref[:, 2].copy()
    base_height = root_pos[:, 2].copy()
    root_quat_ref = _rpy_to_quaternion_xyzw(root_rpy_ref[:, 0], root_rpy_ref[:, 1], root_rpy_ref[:, 2])
    root_quat = _rpy_to_quaternion_xyzw(root_rpy[:, 0], root_rpy[:, 1], root_rpy[:, 2])
    amp_state = np.concatenate(
        (joint_pos, base_lin_vel, base_ang_vel, joint_vel, base_height[:, None]), axis=1
    ).astype(np.float32)
    if amp_state.shape[1] != AMP_STATE_DIM or not np.isfinite(amp_state).all():
        raise ValueError(f"invalid 31D AMP state generated from {path}")

    return {
        "time_s": times.astype(np.float32),
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "joint_pos_ref": joint_pos_ref,
        "joint_vel_ref": joint_vel_ref,
        "base_lin_vel": base_lin_vel,
        "base_ang_vel": base_ang_vel,
        "base_height": base_height,
        "base_height_ref": base_height_ref,
        "root_pos": root_pos,
        "root_rpy": root_rpy,
        "root_quat_xyzw": root_quat,
        "root_pos_ref": root_pos_ref,
        "root_rpy_ref": root_rpy_ref,
        "root_quat_xyzw_ref": root_quat_ref,
        "foot_contact": foot_contact,
        "command_b": command,
        "torque": torque,
        "gait_name": gait_name,
        "amp_state": amp_state,
        "amp_transition": build_transitions(amp_state),
    }


def build_motion_arrays(
    data: Mapping[str, np.ndarray],
    foot_pos_body: np.ndarray,
    foot_vel_body: np.ndarray,
) -> dict[str, np.ndarray]:
    """Attach IsaacLab-derived foot kinematics to one parsed MPC sequence."""

    frame_count = int(data["amp_state"].shape[0])
    foot_pos_body = _finite_array(
        foot_pos_body, shape=(frame_count, 4, 3), name="foot_pos_body"
    )
    foot_vel_body = _finite_array(
        foot_vel_body, shape=(frame_count, 4, 3), name="foot_vel_body"
    )
    required = (
        "time_s", "joint_pos", "joint_vel", "base_lin_vel", "base_ang_vel", "base_height",
        "root_pos", "root_rpy", "root_quat_xyzw", "foot_contact", "command_b", "torque",
        "gait_name", "amp_state", "amp_transition", "joint_pos_ref", "joint_vel_ref",
        "base_height_ref", "root_pos_ref", "root_rpy_ref", "root_quat_xyzw_ref",
    )
    missing = [name for name in required if name not in data]
    if missing:
        raise ValueError(f"parsed MPC data is missing fields: {', '.join(missing)}")
    arrays = {name: np.asarray(data[name]) for name in required}
    arrays["foot_pos_body"] = foot_pos_body
    arrays["foot_vel_body"] = foot_vel_body
    if arrays["amp_state"].shape != (frame_count, AMP_STATE_DIM):
        raise ValueError("amp_state must be [N, 31]")
    if arrays["amp_transition"].shape != (frame_count - 1, AMP_TRANSITION_DIM):
        raise ValueError("amp_transition must be [N-1, 62]")
    if not np.isfinite(arrays["amp_state"]).all() or not np.isfinite(arrays["amp_transition"]).all():
        raise ValueError("AMP arrays must be finite")
    return arrays


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_motion_npz(
    output: str | Path,
    arrays: Mapping[str, np.ndarray],
    *,
    name: str,
    style: str,
    source: str | Path,
    fps: float = 50.0,
) -> Path:
    """Save the v3 per-sequence format consumed by DreamWaQ AMP and replay."""

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source = Path(source)
    if not np.isfinite(float(fps)) or float(fps) <= 0.0:
        raise ValueError("fps must be positive and finite")
    np.savez_compressed(
        output,
        schema=np.array("gogo_a1_pace_amp_motion/v3"),
        name=np.array(name),
        style=np.array(style),
        fps=np.array(float(fps), dtype=np.float32),
        joint_names=np.asarray(AMP_JOINT_ORDER),
        foot_names=np.asarray(("FL", "FR", "RL", "RR")),
        **{key: np.asarray(value) for key, value in arrays.items()},
    )
    metadata_path = output.with_suffix(output.suffix + ".json")
    metadata_path.write_text(
        json.dumps(
            {
                "schema": "gogo_a1_pace_amp_motion/v3",
                "name": name,
                "style": style,
                "fps": float(fps),
                "source": str(source.resolve()),
                "source_sha256": _sha256(source) if source.is_file() else None,
                "amp_state_source": "actual_robot_state",
                "amp_state_dim": AMP_STATE_DIM,
                "amp_transition_dim": AMP_TRANSITION_DIM,
                "joint_order": list(AMP_JOINT_ORDER),
                "foot_order": ["FL", "FR", "RL", "RR"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output


__all__ = [
    "AMP_JOINT_ORDER",
    "AMP_STATE_DIM",
    "AMP_TRANSITION_DIM",
    "REQUIRED_CSV_COLUMNS",
    "build_motion_arrays",
    "build_transitions",
    "load_mpc_csv",
    "pack_mpc_amp_state",
    "save_motion_npz",
    "validate_times",
]
