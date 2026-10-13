#!/usr/bin/env python3
"""Convert expanded A1 MPC CSV logs into the DreamWaQ AMP v3 dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--min_frames", type=int, default=50)
parser.add_argument("--preserve-transitions", action="store_true")
parser.add_argument("--source_fps", type=float, default=50.0)
parser.add_argument("--target_fps", type=float, default=50.0)
args = parser.parse_args()

from gogo_learn.dreamwaq.mpc_amp_dataset import (
    AMP_JOINT_ORDER,
    AMP_STATE_DIM,
    AMP_TRANSITION_DIM,
    build_motion_arrays,
    load_mpc_csv,
    save_motion_npz,
)


OUTPUT_JOINT_ORDER = tuple(AMP_JOINT_ORDER)
OUTPUT_FOOT_ORDER = ("FL", "FR", "RL", "RR")
TRANSITION_SPECS = {
    "transition_forward_to_backward": ("forward", "backward", "backward"),
    "transition_backward_to_turn_left": ("backward", "turn_left", "turn_left"),
    "transition_turn_left_to_turn_right": ("turn_left", "turn_right", "turn_right"),
    "transition_forward_to_lateral_left": ("forward", "lateral_left", "lateral_left"),
    "transition_lateral_right_to_turn_right": ("lateral_right", "turn_right", "turn_right"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _style_from_command(command: np.ndarray, gait_name: np.ndarray, stem: str) -> str:
    name = stem.lower()
    for transition_name, (_, _, target_style) in TRANSITION_SPECS.items():
        if name == transition_name or name.startswith(transition_name + "_"):
            return target_style
    for prefix in ("forward_fast", "forward_medium", "forward_slow", "backward", "lateral_left",
                   "lateral_right", "turn_left", "turn_right", "mixed_left", "mixed_right", "stand"):
        if name == prefix or name.startswith(prefix + "_"):
            return prefix
    mean_command = np.asarray(command, dtype=np.float64).mean(axis=0)
    if np.linalg.norm(mean_command) <= 0.03:
        return "stand"
    if abs(mean_command[0]) > 0.03 and abs(mean_command[2]) > 0.03:
        return "mixed_left" if mean_command[2] > 0.0 else "mixed_right"
    if abs(mean_command[0]) >= max(abs(mean_command[1]), abs(mean_command[2])):
        if mean_command[0] < 0.0:
            return "backward"
        return "forward_slow" if mean_command[0] <= 0.35 else ("forward_medium" if mean_command[0] < 0.75 else "forward_fast")
    if abs(mean_command[1]) >= abs(mean_command[2]):
        return "lateral_left" if mean_command[1] > 0.0 else "lateral_right"
    return "turn_left" if mean_command[2] > 0.0 else "turn_right"


def _segment_ranges(
    data: dict[str, np.ndarray],
    min_frames: int,
    *,
    preserve_transitions: bool = False,
    source_stem: str = "",
) -> list[tuple[int, int]]:
    command = data["command_b"]
    gait = data["gait_name"]
    if preserve_transitions:
        stem = source_stem.lower()
        if any(stem == name or stem.startswith(name + "_") for name in TRANSITION_SPECS):
            return [(0, len(command))] if len(command) >= min_frames else []
    starts = [0]
    for index in range(1, len(command)):
        command_changed = not np.allclose(command[index], command[index - 1], atol=0.025, rtol=0.0)
        gait_changed = gait[index] != gait[index - 1]
        if command_changed or gait_changed:
            starts.append(index)
    starts.append(len(command))
    ranges = []
    for start, end in zip(starts[:-1], starts[1:]):
        if end - start >= min_frames:
            ranges.append((start, end))
    return ranges


def derive_foot_kinematics(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate A1 foot frames from the checked-in A1 URDF dimensions."""

    joint_pos = np.asarray(data["joint_pos"], dtype=np.float64).reshape(-1, 4, 3)
    leg_offset_x = np.asarray((0.1805, 0.1805, -0.1805, -0.1805), dtype=np.float64)
    leg_offset_y = np.asarray((0.047, -0.047, 0.047, -0.047), dtype=np.float64)
    mirror = np.asarray((1.0, -1.0, 1.0, -1.0), dtype=np.float64)
    thigh_offset = 0.0838
    thigh_length = 0.2
    calf_length = 0.2

    haa = joint_pos[:, :, 0]
    hfe = joint_pos[:, :, 1]
    kfe = joint_pos[:, :, 2]
    cos_haa, sin_haa = np.cos(haa), np.sin(haa)
    first_angle = hfe
    second_angle = hfe + kfe
    cos_first, sin_first = np.cos(first_angle), np.sin(first_angle)
    cos_second, sin_second = np.cos(second_angle), np.sin(second_angle)
    foot_pos_body = np.empty((joint_pos.shape[0], 4, 3), dtype=np.float64)
    foot_pos_body[:, :, 0] = leg_offset_x[None, :] - thigh_length * sin_first - calf_length * sin_second
    foot_pos_body[:, :, 1] = (
        leg_offset_y[None, :]
        + mirror[None, :] * thigh_offset * cos_haa
        + thigh_length * sin_haa * cos_first
        + calf_length * sin_haa * cos_second
    )
    foot_pos_body[:, :, 2] = -thigh_length * cos_haa * cos_first - calf_length * cos_haa * cos_second
    foot_pos_body = foot_pos_body.astype(np.float32)
    dt = float(np.median(np.diff(data["time_s"])))
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("MPC timestamps must have a positive finite frame interval")
    if foot_pos_body.shape[0] > 1:
        foot_vel_body = np.gradient(foot_pos_body, dt, axis=0, edge_order=1).astype(np.float32)
    else:
        foot_vel_body = np.zeros_like(foot_pos_body)
    return foot_pos_body, foot_vel_body


def main() -> int:
    if not args.source.is_dir():
        raise FileNotFoundError(f"MPC CSV directory does not exist: {args.source}")
    if args.min_frames < 2:
        raise ValueError("--min_frames must be at least 2")
    if not np.isfinite(args.target_fps) or args.target_fps <= 0.0:
        raise ValueError("--target_fps must be positive and finite")

    args.output.mkdir(parents=True, exist_ok=True)
    styles: dict[str, list[str]] = {"stand": []}
    records = []
    excluded = []
    sequence_arrays = []
    sequence_names = []
    sequence_index = 0
    for csv_path in sorted(args.source.glob("*.csv")):
        data = load_mpc_csv(csv_path)
        for segment_index, (start, end) in enumerate(
            _segment_ranges(
                data, args.min_frames,
                preserve_transitions=args.preserve_transitions,
                source_stem=csv_path.stem,
            )
        ):
            segment = {
                key: value[start:end].copy()
                for key, value in data.items()
                if isinstance(value, np.ndarray) and key != "amp_transition"
            }
            segment["amp_transition"] = np.concatenate(
                (segment["amp_state"][:-1], segment["amp_state"][1:]), axis=1
            )
            segment["time_s"] -= segment["time_s"][0]
            style = _style_from_command(segment["command_b"], segment["gait_name"], csv_path.stem)
            transition_key = next(
                (
                    name for name in TRANSITION_SPECS
                    if csv_path.stem.lower() == name or csv_path.stem.lower().startswith(name + "_")
                ),
                None,
            )
            foot_pos, foot_vel = derive_foot_kinematics(segment)
            arrays = build_motion_arrays(segment, foot_pos, foot_vel)
            name = f"{csv_path.stem}_{segment_index:03d}"
            output_path = args.output / f"{name}.npz"
            save_motion_npz(output_path, arrays, name=name, style=style, source=csv_path, fps=args.target_fps)
            styles.setdefault(style, []).append(output_path.name)
            sequence_arrays.append(arrays)
            sequence_names.append(name)
            records.append(
                {
                    "name": name,
                    "style": style,
                    "source": str(csv_path.resolve()),
                    "source_sha256": sha256(csv_path),
                    "output": output_path.name,
                    "output_sha256": sha256(output_path),
                    "frames": int(arrays["amp_state"].shape[0]),
                    "duration_s": float(arrays["time_s"][-1]),
                    "command_b_mean": arrays["command_b"].mean(axis=0).tolist(),
                    "gait_names": sorted(set(str(value) for value in arrays["gait_name"])),
                    "amp_state_dim": AMP_STATE_DIM,
                    "amp_transition_dim": AMP_TRANSITION_DIM,
                }
            )
            if transition_key is not None:
                transition_from, transition_to, _ = TRANSITION_SPECS[transition_key]
                records[-1]["transition_from"] = transition_from
                records[-1]["transition_to"] = transition_to
            sequence_index += 1
        if not _segment_ranges(data, args.min_frames):
            excluded.append({"source": str(csv_path.resolve()), "reason": "no_segment_with_minimum_frames"})

    if sequence_arrays:
        aggregate = {
            key: np.concatenate([arrays[key] for arrays in sequence_arrays], axis=0)
            for key in (
                "time_s", "joint_pos", "joint_vel", "joint_pos_ref", "joint_vel_ref",
                "base_lin_vel", "base_ang_vel", "base_height", "base_height_ref",
                "root_pos", "root_rpy", "root_quat_xyzw",
                "root_pos_ref", "root_rpy_ref", "root_quat_xyzw_ref",
                "foot_pos_body", "foot_vel_body",
                "foot_contact", "command_b", "torque", "amp_state",
            )
        }
        np.savez_compressed(
            args.output / "isaaclab_motions.npz",
            schema=np.array("gogo_a1_pace_amp_isaaclab/v1"),
            fps=np.array(float(args.target_fps), dtype=np.float32),
            motions=aggregate["amp_state"],
            sequence_names=np.asarray(sequence_names),
            sequence_lengths=np.asarray([arrays["amp_state"].shape[0] for arrays in sequence_arrays], dtype=np.int32),
            **aggregate,
        )

    required_styles = {
        "stand", "forward_slow", "forward_medium", "forward_fast", "backward",
        "lateral_left", "lateral_right", "turn_left", "turn_right", "mixed_left", "mixed_right",
    }
    manifest = {
        "schema": "gogo_a1_pace_amp/v3",
        "fps": float(args.target_fps),
        "amp_state_dim": AMP_STATE_DIM,
        "amp_transition_dim": AMP_TRANSITION_DIM,
        "amp_state_source": "actual_robot_state",
        "amp_state_contract": "dof_pos+base_lin_vel+base_ang_vel+dof_vel+base_height",
        "base_height_definition": "root_z_minus_flat_ground_z",
        "joint_order": list(OUTPUT_JOINT_ORDER),
        "foot_order": list(OUTPUT_FOOT_ORDER),
        "styles": styles,
        "required_styles": sorted(required_styles),
        "motions": records,
        "excluded": excluded,
        "source_directory": str(args.source.resolve()),
        "num_sequences": sequence_index,
        "isaaclab_output": "isaaclab_motions.npz",
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "sequences": sequence_index, "excluded": excluded}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
