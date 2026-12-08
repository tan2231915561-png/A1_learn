"""Validated loading and frame selection for A1 MPC AMP replay."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ReplayMotion:
    name: str
    style: str
    fps: float
    amp_state: np.ndarray
    amp_transition: np.ndarray
    time_s: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    root_pos: np.ndarray
    root_quat_xyzw: np.ndarray
    base_lin_vel: np.ndarray
    base_ang_vel: np.ndarray
    base_height: np.ndarray
    foot_pos_body: np.ndarray
    foot_vel_body: np.ndarray
    foot_contact: np.ndarray
    command_b: np.ndarray
    torque: np.ndarray
    gait_name: np.ndarray


REPLAY_FIELDS = (
    "amp_state", "amp_transition", "time_s", "joint_pos", "joint_vel", "root_pos",
    "root_quat_xyzw", "base_lin_vel", "base_ang_vel", "base_height", "foot_pos_body",
    "foot_vel_body", "foot_contact", "command_b", "torque", "gait_name",
)
REQUIRED_REPLAY_FIELDS = tuple(
    field for field in REPLAY_FIELDS if field not in {"torque", "gait_name"}
)


def frame_index(frame: int, frame_count: int, *, speed: float = 1.0, loop: bool = True) -> int:
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if not np.isfinite(float(speed)) or float(speed) <= 0.0:
        raise ValueError("speed must be positive and finite")
    selected = max(0, int(np.floor(float(frame) * float(speed))))
    return selected % frame_count if loop else min(selected, frame_count - 1)


def _select_output(manifest: dict, manifest_path: Path, sequence: str) -> tuple[str, str, Path]:
    records = manifest.get("motions", [])
    for record in records:
        name = str(record.get("name", ""))
        output = str(record.get("output", ""))
        if sequence in {name, Path(output).stem}:
            return name, str(record.get("style", "unknown")), manifest_path.parent / output
    for style, outputs in manifest.get("styles", {}).items():
        if sequence == style and outputs:
            output = str(outputs[0])
            return Path(output).stem, str(style), manifest_path.parent / output
    raise ValueError(f"sequence {sequence!r} was not found in {manifest_path}")


def load_replay_motion(manifest: str | Path, *, sequence: str = "first") -> ReplayMotion:
    manifest_path = Path(manifest).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema") != "gogo_a1_pace_amp/v3":
        raise ValueError(f"unsupported replay manifest schema: {payload.get('schema')!r}")
    if int(payload.get("amp_state_dim", 0)) != 31 or int(payload.get("amp_transition_dim", 0)) != 62:
        raise ValueError("replay manifest must declare AMP dimensions 31 and 62")
    records = payload.get("motions", [])
    if sequence == "first":
        if not records:
            raise ValueError("replay manifest contains no motions")
        sequence = str(records[0]["name"])
    name, style, output_path = _select_output(payload, manifest_path, sequence)
    if not output_path.is_file():
        raise FileNotFoundError(f"replay motion file does not exist: {output_path}")

    with np.load(output_path, allow_pickle=False) as loaded:
        missing = [field for field in REQUIRED_REPLAY_FIELDS if field not in loaded.files]
        if missing:
            raise ValueError(f"{output_path} is missing replay fields: {', '.join(missing)}")
        arrays = {field: loaded[field].copy() for field in REQUIRED_REPLAY_FIELDS}
        torque = loaded["torque"].copy() if "torque" in loaded.files else None
        gait_name = loaded["gait_name"].copy() if "gait_name" in loaded.files else None

    frame_count = int(arrays["amp_state"].shape[0])
    # Kinematic conversion datasets may not contain actuator diagnostics.  Keep
    # replay compatible without pretending those values came from the source.
    arrays["torque"] = (
        torque if torque is not None else np.zeros((frame_count, 12), dtype=np.float32)
    )
    arrays["gait_name"] = (
        gait_name if gait_name is not None else np.full((frame_count,), "converted", dtype="<U9")
    )

    expected_shapes = {
        "amp_state": (frame_count, 31),
        "amp_transition": (frame_count - 1, 62),
        "time_s": (frame_count,),
        "joint_pos": (frame_count, 12),
        "joint_vel": (frame_count, 12),
        "root_pos": (frame_count, 3),
        "root_quat_xyzw": (frame_count, 4),
        "base_lin_vel": (frame_count, 3),
        "base_ang_vel": (frame_count, 3),
        "base_height": (frame_count,),
        "foot_pos_body": (frame_count, 4, 3),
        "foot_vel_body": (frame_count, 4, 3),
        "foot_contact": (frame_count, 4),
        "command_b": (frame_count, 3),
        "torque": (frame_count, 12),
        "gait_name": (frame_count,),
    }
    for field, shape in expected_shapes.items():
        if arrays[field].shape != shape:
            raise ValueError(f"{output_path} field {field} expected {shape}, got {arrays[field].shape}")
    if frame_count < 2 or not np.isfinite(arrays["amp_state"]).all() or not np.isfinite(arrays["amp_transition"]).all():
        raise ValueError(f"{output_path} contains invalid AMP arrays")
    if not np.all(np.diff(arrays["time_s"]) > 0.0):
        raise ValueError(f"{output_path} timestamps are not strictly increasing")
    quat_norm = np.linalg.norm(arrays["root_quat_xyzw"], axis=1)
    if not np.allclose(quat_norm, 1.0, atol=1.0e-5):
        raise ValueError(f"{output_path} root quaternions are not normalized")

    return ReplayMotion(name=name, style=style, fps=float(payload["fps"]), **arrays)


__all__ = ["REPLAY_FIELDS", "ReplayMotion", "frame_index", "load_replay_motion"]
