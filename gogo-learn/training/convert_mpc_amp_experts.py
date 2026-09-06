#!/usr/bin/env python3
"""Convert validated Convex MPC telemetry into a 50 Hz AMP expert dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gogo_learn.dreamwaq.amp_motion import AMP_JOINT_ORDER


STYLE_BY_NAME = {
    "forward_slow": "forward_slow",
    "forward_medium": "forward_medium",
    "forward_fast": "forward_fast",
    "backward": "backward",
    "lateral_left": "lateral_left",
    "lateral_right": "lateral_right",
    "turn_left": "turn_left",
    "turn_right": "turn_right",
    "mixed_left": "mixed_left",
    "mixed_right": "mixed_right",
}

HARD_LIMIT_LOWER = np.array([-0.802851455917, -1.0471975512, -2.6965336943] * 4)
HARD_LIMIT_UPPER = np.array([0.802851455917, 4.18879020479, -0.916297857297] * 4)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _interp(values: np.ndarray, source_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.interp(target_t, source_t, values[:, column]) for column in range(values.shape[1])],
        axis=1,
    )


def load_jsonl(path: Path) -> tuple[dict, list[dict]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    metadata = json.loads(lines[0])["metadata"]
    samples = [json.loads(line) for line in lines[1:]]
    if tuple(metadata["joint_order"]) != AMP_JOINT_ORDER:
        raise ValueError(f"joint order mismatch in {path}")
    return metadata, samples


def convert_one(path: Path, output: Path, *, target_fps: float) -> dict:
    metadata, samples = load_jsonl(path)
    t = np.asarray([sample["t"] for sample in samples], dtype=np.float64)
    if not np.all(np.diff(t) > 0.0):
        raise ValueError(f"timestamps are not strictly increasing: {path}")
    target_count = int(np.floor(t[-1] * target_fps)) + 1
    target_t = np.arange(target_count, dtype=np.float64) / target_fps

    joint_pos_raw = np.asarray([sample["joint_pos"] for sample in samples], dtype=np.float64)
    foot_pos_raw = np.asarray([sample["foot_pos_body"] for sample in samples], dtype=np.float64)
    base_lin_raw = np.asarray([sample["base_lin_vel_b"] for sample in samples], dtype=np.float64)
    base_ang_raw = np.asarray([sample["base_ang_vel_b"] for sample in samples], dtype=np.float64)
    base_height_raw = np.asarray([sample["base_height"] for sample in samples], dtype=np.float64)
    contact_raw = np.asarray([sample["foot_contact"] for sample in samples], dtype=np.float64)

    joint_pos = _interp(joint_pos_raw, t, target_t)
    joint_vel = np.gradient(joint_pos, 1.0 / target_fps, axis=0, edge_order=1)
    foot_pos_body = _interp(foot_pos_raw.reshape(len(samples), 12), t, target_t).reshape(-1, 4, 3)
    base_lin_vel = _interp(base_lin_raw, t, target_t)
    base_ang_vel = _interp(base_ang_raw, t, target_t)
    base_height = np.interp(target_t, t, base_height_raw)
    nearest = np.searchsorted(t, target_t, side="left").clip(0, len(t) - 1)
    foot_contact = contact_raw[nearest] >= 0.5

    arrays = (joint_pos, joint_vel, foot_pos_body, base_lin_vel, base_ang_vel, base_height)
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError(f"non-finite converted data: {path}")
    limit_violation = (joint_pos < HARD_LIMIT_LOWER[None, :]) | (joint_pos > HARD_LIMIT_UPPER[None, :])
    if limit_violation.any():
        frame, joint = np.argwhere(limit_violation)[0]
        raise ValueError(f"hard limit violation in {path.name}: frame={frame}, joint={AMP_JOINT_ORDER[joint]}")

    command = np.asarray(metadata["command_b"], dtype=np.float64)
    np.savez_compressed(
        output,
        schema=np.array("gogo_a1_pace_amp_motion/v2"),
        name=np.array(metadata["name"]),
        style=np.array(STYLE_BY_NAME[metadata["name"]]),
        fps=np.array(target_fps),
        joint_names=np.asarray(AMP_JOINT_ORDER),
        command_b=command,
        time_s=target_t,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        foot_pos_body=foot_pos_body,
        foot_contact=foot_contact,
        base_lin_vel=base_lin_vel,
        base_ang_vel=base_ang_vel,
        root_height=base_height,
    )
    return {
        "name": metadata["name"],
        "style": STYLE_BY_NAME[metadata["name"]],
        "command_b": command.tolist(),
        "source": str(path.resolve()),
        "source_sha256": sha256(path),
        "output_sha256": sha256(output),
        "frames": int(target_count),
        "duration_s": float(target_t[-1]),
        "mean_base_lin_vel_b": base_lin_vel.mean(axis=0).tolist(),
        "mean_base_ang_vel_b": base_ang_vel.mean(axis=0).tolist(),
        "joint_min": joint_pos.min(axis=0).tolist(),
        "joint_max": joint_pos.max(axis=0).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPO_ROOT / "data/amp/mpc_raw")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data/amp/a1_pace_mpc_v1")
    parser.add_argument("--stand-source", type=Path, default=REPO_ROOT / "data/amp/a1_pace_v1/stand.npz")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    styles = {"stand": ["stand.npz"]}
    records = []
    stand_output = args.output / "stand.npz"
    shutil.copyfile(args.stand_source, stand_output)
    records.append(
        {
            "name": "stand",
            "style": "stand",
            "source": str(args.stand_source.resolve()),
            "source_sha256": sha256(args.stand_source),
            "output_sha256": sha256(stand_output),
            "frames": int(np.load(stand_output)["joint_pos"].shape[0]),
            "duration_s": 2.0,
        }
    )

    for path in sorted(args.source.glob("*.jsonl")):
        if path.stem not in STYLE_BY_NAME:
            continue
        output_path = args.output / f"{path.stem}.npz"
        record = convert_one(path, output_path, target_fps=50.0)
        records.append(record)
        styles[record["style"]] = [output_path.name]

    required_styles = {"stand", *STYLE_BY_NAME.values()}
    missing = sorted(required_styles - styles.keys())
    if missing:
        raise ValueError(f"missing MPC AMP styles: {missing}")
    manifest = {
        "schema": "gogo_a1_pace_amp/v2",
        "fps": 50.0,
        "joint_order": list(AMP_JOINT_ORDER),
        "foot_order": ["FL", "FR", "RL", "RR"],
        "styles": styles,
        "omnidirectional_coverage": True,
        "amp_state_contract": "dof_pos+base_lin_vel+base_ang_vel+dof_vel+base_height",
        "amp_state_dim": 31,
        "motions": records,
        "excluded": [],
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "styles": styles}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
