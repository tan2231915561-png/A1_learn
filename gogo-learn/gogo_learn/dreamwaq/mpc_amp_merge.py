"""Merge validated A1 actual-state AMP datasets without crossing boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .mpc_amp_replay import load_replay_motion


REQUIRED_STYLES = (
    "stand", "forward_slow", "forward_medium", "forward_fast", "backward",
    "lateral_left", "lateral_right", "turn_left", "turn_right", "mixed_left", "mixed_right",
)
METADATA_FIELDS = {"schema", "name", "style", "fps", "joint_names", "foot_names"}
JOINT_ORDER = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]
FOOT_ORDER = ["FL", "FR", "RL", "RR"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "gogo_a1_pace_amp/v3":
        raise ValueError(f"unsupported source manifest schema: {payload.get('schema')!r}")
    if payload.get("amp_state_source") != "actual_robot_state":
        raise ValueError("source manifest must declare amp_state_source=actual_robot_state")
    if float(payload.get("fps", 0.0)) != 50.0:
        raise ValueError("source manifest fps must be 50.0")
    if payload.get("joint_order") != JOINT_ORDER or payload.get("foot_order") != FOOT_ORDER:
        raise ValueError("source joint or foot order does not match A1 AMP contract")
    return payload


def merge_mpc_amp_datasets(
    source_manifests: Iterable[str | Path], output: str | Path, *, require_complete: bool = True
) -> Path:
    """Merge source v3 datasets into a complete actual-state AMP dataset."""

    sources = [Path(path).resolve() for path in source_manifests]
    if not sources:
        raise ValueError("at least one source manifest is required")
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory must be empty or absent: {output}")
    output.mkdir(parents=True, exist_ok=True)

    styles: dict[str, list[str]] = {style: [] for style in REQUIRED_STYLES}
    records: list[dict] = []
    aggregate_arrays: dict[str, list[np.ndarray]] = {}
    sequence_names: list[str] = []
    sequence_lengths: list[int] = []
    time_offset = 0.0
    for manifest_path in sources:
        manifest = _load_manifest(manifest_path)
        source_tag = manifest_path.parent.name
        for record in manifest.get("motions", []):
            old_name = str(record.get("name", ""))
            if not old_name:
                raise ValueError(f"source motion has no name: {manifest_path}")
            motion = load_replay_motion(manifest_path, sequence=old_name)
            source_output = manifest_path.parent / str(record["output"])
            new_name = f"{source_tag}__{old_name}"
            new_output = output / f"{new_name}.npz"
            if new_output.exists():
                raise ValueError(f"duplicate merged motion name: {new_name}")

            with np.load(source_output, allow_pickle=False) as loaded:
                payload = {key: loaded[key].copy() for key in loaded.files}
            payload["name"] = np.array(new_name)
            payload["style"] = np.array(motion.style)
            np.savez_compressed(new_output, **payload)
            source_metadata = source_output.with_suffix(source_output.suffix + ".json")
            if source_metadata.is_file():
                metadata = json.loads(source_metadata.read_text(encoding="utf-8"))
                metadata.update({"name": new_name, "source_manifest": str(manifest_path)})
                new_output.with_suffix(new_output.suffix + ".json").write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8"
                )

            with np.load(new_output, allow_pickle=False) as loaded:
                for key in loaded.files:
                    if key in METADATA_FIELDS:
                        continue
                    value = loaded[key].copy()
                    if key == "time_s":
                        value = value.astype(np.float32) + np.float32(time_offset)
                    aggregate_arrays.setdefault(key, []).append(value)
            frame_count = int(motion.amp_state.shape[0])
            sequence_names.append(new_name)
            sequence_lengths.append(frame_count)
            styles.setdefault(motion.style, []).append(new_output.name)
            records.append(
                {
                    "name": new_name,
                    "style": motion.style,
                    "output": new_output.name,
                    "source_dataset": str(manifest_path.parent),
                    "source_sequence": old_name,
                    "source_manifest_sha256": _sha256(manifest_path),
                    "frames": frame_count,
                    "duration_s": float(motion.time_s[-1] - motion.time_s[0]),
                    "amp_state_dim": 31,
                    "amp_transition_dim": 62,
                }
            )
            time_offset += float(motion.time_s[-1] - motion.time_s[0]) + 0.02

    missing_styles = [style for style in REQUIRED_STYLES if not styles.get(style)]
    if require_complete and missing_styles:
        raise ValueError(f"merged dataset is missing required styles: {', '.join(missing_styles)}")
    aggregate = {key: np.concatenate(values, axis=0) for key, values in aggregate_arrays.items()}
    np.savez_compressed(
        output / "isaaclab_motions.npz",
        schema=np.array("gogo_a1_pace_amp_isaaclab/v1"),
        fps=np.array(50.0, dtype=np.float32),
        motions=aggregate["amp_state"],
        sequence_names=np.asarray(sequence_names),
        sequence_lengths=np.asarray(sequence_lengths, dtype=np.int32),
        **aggregate,
    )
    manifest = {
        "schema": "gogo_a1_pace_amp/v3",
        "fps": 50.0,
        "amp_state_dim": 31,
        "amp_transition_dim": 62,
        "amp_state_source": "actual_robot_state",
        "amp_state_contract": "dof_pos+base_lin_vel+base_ang_vel+dof_vel+base_height",
        "base_height_definition": "root_z_minus_flat_ground_z",
        "joint_order": JOINT_ORDER,
        "foot_order": FOOT_ORDER,
        "styles": styles,
        "required_styles": list(REQUIRED_STYLES),
        "motions": records,
        "source_manifests": [str(path) for path in sources],
        "num_sequences": len(records),
        "total_frames": int(sum(sequence_lengths)),
        "isaaclab_output": "isaaclab_motions.npz",
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


__all__ = ["merge_mpc_amp_datasets"]
