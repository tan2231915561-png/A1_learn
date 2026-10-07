"""Pure catalog, transform, interpolation, and MuJoCo binding helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .mpc_amp_replay import ReplayMotion


@dataclass(frozen=True)
class MotionEntry:
    index: int
    name: str
    style: str
    output: str
    frames: int
    duration_s: float


@dataclass(frozen=True)
class RecordedState:
    time_s: float
    root_pos: np.ndarray
    root_quat_xyzw: np.ndarray
    base_lin_vel_body: np.ndarray
    base_ang_vel_body: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray


@dataclass(frozen=True)
class MujocoBinding:
    root_qpos_address: int
    root_dof_address: int
    joint_qpos_addresses: np.ndarray
    joint_dof_addresses: np.ndarray


def resolve_manifest_path(dataset: str | Path) -> Path:
    """Resolve a dataset directory or manifest path to an existing manifest."""
    path = Path(dataset).expanduser().resolve()
    if path.is_dir():
        path = path / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"manifest file does not exist: {path}")
    return path


def _strict_integer(value: Any, *, context: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{context} must be an integer, got {value!r}")
    return int(value)


def _strict_real(value: Any, *, context: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{context} must be a number, got {value!r}")
    converted = float(value)
    if not np.isfinite(converted):
        raise ValueError(f"{context} must be finite, got {value!r}")
    return converted


def _manifest_integer(payload: dict[str, Any], field: str, manifest_path: Path) -> int:
    return _strict_integer(
        payload.get(field),
        context=f"manifest {manifest_path} field {field!r}",
    )


def load_motion_catalog(dataset: str | Path) -> list[MotionEntry]:
    """Load and validate the ordered motion catalog from a replay manifest."""
    manifest_path = resolve_manifest_path(dataset)
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in manifest {manifest_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"manifest must contain a JSON object: {manifest_path}")
    if payload.get("schema") != "gogo_a1_pace_amp/v3":
        raise ValueError(
            f"manifest {manifest_path} has unsupported replay schema: "
            f"{payload.get('schema')!r}; expected 'gogo_a1_pace_amp/v3'"
        )
    fps_context = f"manifest {manifest_path} field 'fps'"
    fps = _strict_real(payload.get("fps"), context=fps_context)
    if fps <= 0.0:
        raise ValueError(f"{fps_context} must be positive, got {fps!r}")
    joint_order = payload.get("joint_order")
    joint_order_context = f"manifest {manifest_path} field 'joint_order'"
    if (
        not isinstance(joint_order, list)
        or not joint_order
        or any(not isinstance(name, str) or not name for name in joint_order)
        or len(set(joint_order)) != len(joint_order)
    ):
        raise ValueError(
            f"{joint_order_context} must be a non-empty list of unique non-empty strings"
        )
    amp_state_dim = _manifest_integer(payload, "amp_state_dim", manifest_path)
    amp_transition_dim = _manifest_integer(payload, "amp_transition_dim", manifest_path)
    if amp_state_dim != 31:
        raise ValueError(
            f"manifest {manifest_path} field 'amp_state_dim' must equal 31, "
            f"got {amp_state_dim}"
        )
    if amp_transition_dim != 62:
        raise ValueError(
            f"manifest {manifest_path} field 'amp_transition_dim' must equal 62, "
            f"got {amp_transition_dim}"
        )
    records = payload.get("motions")
    if not isinstance(records, list) or not records:
        raise ValueError(
            f"manifest {manifest_path} field 'motions' must be a non-empty list"
        )
    if "num_sequences" in payload:
        num_sequences = _manifest_integer(payload, "num_sequences", manifest_path)
        if num_sequences != len(records):
            raise ValueError(
                f"manifest {manifest_path} field 'num_sequences' is {num_sequences}, "
                f"but the manifest contains {len(records)} motions"
            )

    catalog: list[MotionEntry] = []
    names: set[str] = set()
    for one_based_index, record in enumerate(records, start=1):
        record_context = f"manifest {manifest_path} motion {one_based_index}"
        if not isinstance(record, dict):
            raise ValueError(f"{record_context} must be an object")
        name = record.get("name")
        style = record.get("style")
        output = record.get("output")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{record_context} field 'name' must be a non-empty string")
        if name in names:
            raise ValueError(f"manifest {manifest_path} contains duplicate motion name {name!r}")
        if not isinstance(style, str) or not style:
            raise ValueError(f"{record_context} field 'style' must be a non-empty string")
        if not isinstance(output, str) or not output:
            raise ValueError(f"{record_context} field 'output' must be a non-empty string")
        frames_context = f"{record_context} field 'frames'"
        frames = _strict_integer(record.get("frames"), context=frames_context)
        if frames <= 0:
            raise ValueError(f"{frames_context} must be positive, got {frames!r}")
        duration_context = f"{record_context} field 'duration_s'"
        duration_s = _strict_real(record.get("duration_s"), context=duration_context)
        if duration_s < 0.0:
            raise ValueError(
                f"{duration_context} must be non-negative, got {duration_s!r}"
            )
        names.add(name)
        catalog.append(
            MotionEntry(
                index=one_based_index,
                name=name,
                style=style,
                output=output,
                frames=frames,
                duration_s=duration_s,
            )
        )
    return catalog


def _candidate_names(catalog: Sequence[MotionEntry]) -> str:
    return ", ".join(entry.name for entry in catalog)


def select_motion_entries(
    catalog: Sequence[MotionEntry],
    *,
    index: int | None = None,
    sequence: str | None = None,
    style: str | None = None,
    play_all: bool = False,
) -> list[MotionEntry]:
    """Select motions with exactly one selector, defaulting to the first motion."""
    entries = list(catalog)
    if not entries:
        raise ValueError("motion catalog is empty")
    active = int(index is not None) + int(sequence is not None) + int(style is not None) + int(bool(play_all))
    if active > 1:
        raise ValueError("exactly one of index, sequence, style, or play_all may be selected")
    if active == 0:
        return [entries[0]]
    if index is not None:
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"index must be an integer, got {index!r}")
        selected_index = int(index)
        if selected_index < 1 or selected_index > len(entries):
            raise ValueError(
                f"index must be between 1 and {len(entries)}, got {selected_index!r}"
            )
        return [entries[selected_index - 1]]
    if play_all:
        return entries
    if style is not None:
        selected = [entry for entry in entries if entry.style == style]
        if not selected:
            styles = ", ".join(dict.fromkeys(entry.style for entry in entries))
            raise ValueError(f"unknown style {style!r}; available styles: {styles}")
        return selected

    assert sequence is not None
    exact = [entry for entry in entries if entry.name == sequence or Path(entry.output).stem == sequence]
    if len(exact) == 1:
        return exact
    matches = [
        entry
        for entry in entries
        if sequence in entry.name
        or entry.name.endswith(sequence)
        or sequence in Path(entry.output).stem
        or Path(entry.output).stem.endswith(sequence)
    ]
    if len(matches) == 1:
        return matches
    if not matches:
        raise ValueError(
            f"sequence {sequence!r} was not found; candidates: {_candidate_names(entries)}"
        )
    raise ValueError(
        f"sequence {sequence!r} is ambiguous; candidates: {_candidate_names(matches)}"
    )


def _normalized_xyzw(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError("quaternion must be a finite four-vector")
    scale = float(np.max(np.abs(value)))
    if scale == 0.0:
        raise ValueError("quaternion norm must be positive")
    scaled = value / scale
    norm = float(np.linalg.norm(scaled))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("quaternion norm must be positive and finite")
    normalized = scaled / norm
    if not np.isfinite(normalized).all() or float(np.linalg.norm(normalized)) == 0.0:
        raise ValueError("normalized quaternion must be finite and non-zero")
    return normalized


def xyzw_to_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """Normalize an xyzw quaternion and return MuJoCo's wxyz ordering."""
    value = _normalized_xyzw(quaternion)
    return value[[3, 0, 1, 2]]


def quaternion_slerp_xyzw(first: np.ndarray, second: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical-linear interpolate along the shortest normalized quaternion arc."""
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be within [0, 1]")
    q0 = _normalized_xyzw(first)
    q1 = _normalized_xyzw(second)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return _normalized_xyzw(q0 + alpha * (q1 - q0))
    theta = float(np.arccos(dot))
    sin_theta = float(np.sin(theta))
    if abs(sin_theta) <= 1.0e-12:
        return q0.copy()
    result = (
        np.sin((1.0 - alpha) * theta) / sin_theta * q0
        + np.sin(alpha * theta) / sin_theta * q1
    )
    return _normalized_xyzw(result)


def rotate_vector_xyzw(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate a body-frame vector into world coordinates using an xyzw quaternion."""
    quat = _normalized_xyzw(quaternion)
    vec = np.asarray(vector, dtype=np.float64)
    if vec.shape != (3,) or not np.isfinite(vec).all():
        raise ValueError("vector must be a finite three-vector")
    cross = np.cross(quat[:3], vec)
    return vec + 2.0 * quat[3] * cross + 2.0 * np.cross(quat[:3], cross)


def localize_root_position(position: np.ndarray, initial_position: np.ndarray) -> np.ndarray:
    """Subtract only the initial X/Y root position and preserve the current Z."""
    localized = np.asarray(position, dtype=np.float64).copy()
    initial = np.asarray(initial_position, dtype=np.float64)
    if localized.shape != (3,) or initial.shape != (3,):
        raise ValueError("root positions must be three-vectors")
    if not np.isfinite(localized).all() or not np.isfinite(initial).all():
        raise ValueError("root positions must be finite")
    localized[:2] -= initial[:2]
    return localized


def _motion_array(motion: ReplayMotion, name: str) -> np.ndarray:
    value = np.asarray(getattr(motion, name), dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError(f"motion field {name} contains non-finite values")
    return value


def interpolate_motion_state(
    motion: ReplayMotion,
    lower: int,
    upper: int,
    alpha: float,
    *,
    origin: str,
) -> RecordedState:
    """Interpolate one recorded interval into a kinematic state."""
    if origin not in {"local", "recorded"}:
        raise ValueError("origin must be 'local' or 'recorded'")
    for name, index in (("lower", lower), ("upper", upper)):
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"{name} interpolation frame index must be an integer")
    lower = int(lower)
    upper = int(upper)
    frame_count = int(np.asarray(motion.time_s).shape[0])
    if not (0 <= lower < frame_count and 0 <= upper < frame_count):
        raise IndexError("interpolation frame is outside the motion")
    if lower > upper:
        raise ValueError("lower interpolation frame must not exceed upper frame")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be within [0, 1]")

    def blend(name: str) -> np.ndarray:
        values = _motion_array(motion, name)
        return (1.0 - alpha) * values[lower] + alpha * values[upper]

    time_s = _motion_array(motion, "time_s")
    root_pos = blend("root_pos")
    if origin == "local":
        root_pos = localize_root_position(root_pos, _motion_array(motion, "root_pos")[0])
    root_quat = _motion_array(motion, "root_quat_xyzw")
    return RecordedState(
        time_s=float((1.0 - alpha) * time_s[lower] + alpha * time_s[upper]),
        root_pos=root_pos,
        root_quat_xyzw=quaternion_slerp_xyzw(root_quat[lower], root_quat[upper], alpha),
        base_lin_vel_body=blend("base_lin_vel"),
        base_ang_vel_body=blend("base_ang_vel"),
        joint_pos=blend("joint_pos"),
        joint_vel=blend("joint_vel"),
    )


def build_mujoco_binding(mujoco: Any, model: Any, joint_names: Sequence[str]) -> MujocoBinding:
    """Bind the recorded free root and hinge joints by MuJoCo joint name."""
    names = [str(name) for name in joint_names]
    if len(set(names)) != len(names):
        raise ValueError("recorded joint names must be unique")
    free_ids = np.flatnonzero(model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
    if free_ids.size != 1:
        raise ValueError("MuJoCo model must contain exactly one free joint")
    joint_ids: list[int] = []
    for name in names:
        joint_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
        if joint_id < 0:
            raise ValueError(f"MuJoCo model is missing recorded joint {name!r}")
        if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError(f"recorded joint {name!r} is not a one-DoF hinge joint")
        joint_ids.append(joint_id)
    free_id = int(free_ids[0])
    return MujocoBinding(
        root_qpos_address=int(model.jnt_qposadr[free_id]),
        root_dof_address=int(model.jnt_dofadr[free_id]),
        joint_qpos_addresses=np.asarray([model.jnt_qposadr[joint_id] for joint_id in joint_ids], dtype=np.int64),
        joint_dof_addresses=np.asarray([model.jnt_dofadr[joint_id] for joint_id in joint_ids], dtype=np.int64),
    )


def apply_recorded_state(
    mujoco: Any,
    model: Any,
    data: Any,
    binding: MujocoBinding,
    state: RecordedState,
) -> None:
    """Write a recorded state directly and refresh derived MuJoCo quantities."""
    root_pos = np.asarray(state.root_pos, dtype=np.float64)
    base_ang_vel_body = np.asarray(state.base_ang_vel_body, dtype=np.float64)
    joint_pos = np.asarray(state.joint_pos, dtype=np.float64)
    joint_vel = np.asarray(state.joint_vel, dtype=np.float64)
    if root_pos.shape != (3,) or joint_pos.shape != binding.joint_qpos_addresses.shape:
        raise ValueError("recorded root/joint position shapes do not match the MuJoCo binding")
    if base_ang_vel_body.shape != (3,):
        raise ValueError("recorded root angular velocity must be a three-vector")
    if joint_vel.shape != binding.joint_dof_addresses.shape:
        raise ValueError("recorded joint velocity shape does not match the MuJoCo binding")
    if (
        not np.isfinite(root_pos).all()
        or not np.isfinite(base_ang_vel_body).all()
        or not np.isfinite(joint_pos).all()
        or not np.isfinite(joint_vel).all()
    ):
        raise ValueError("recorded state contains non-finite position or velocity values")
    if not np.isfinite(float(state.time_s)):
        raise ValueError("recorded state time must be finite")

    root_qpos = int(binding.root_qpos_address)
    root_dof = int(binding.root_dof_address)
    data.qpos[root_qpos : root_qpos + 3] = root_pos
    data.qpos[root_qpos + 3 : root_qpos + 7] = xyzw_to_wxyz(state.root_quat_xyzw)
    data.qvel[root_dof : root_dof + 3] = rotate_vector_xyzw(
        state.root_quat_xyzw, state.base_lin_vel_body
    )
    data.qvel[root_dof + 3 : root_dof + 6] = base_ang_vel_body
    data.qpos[binding.joint_qpos_addresses] = joint_pos
    data.qvel[binding.joint_dof_addresses] = joint_vel
    data.time = float(state.time_s)
    mujoco.mj_forward(model, data)


__all__ = [
    "MotionEntry",
    "RecordedState",
    "MujocoBinding",
    "apply_recorded_state",
    "build_mujoco_binding",
    "interpolate_motion_state",
    "load_motion_catalog",
    "localize_root_position",
    "quaternion_slerp_xyzw",
    "resolve_manifest_path",
    "rotate_vector_xyzw",
    "select_motion_entries",
    "xyzw_to_wxyz",
]
