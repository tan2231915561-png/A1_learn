#!/usr/bin/env python3
"""Audit the A1 MPC DreamWaQ AMP v3 manifest and replay payloads."""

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

from gogo_learn.dreamwaq.mpc_amp_replay import load_replay_motion


REQUIRED_STYLES = (
    "stand", "forward_slow", "forward_medium", "forward_fast", "backward",
    "lateral_left", "lateral_right", "turn_left", "turn_right", "mixed_left", "mixed_right",
)
NUMERIC_FIELDS = (
    "amp_state", "amp_transition", "time_s", "joint_pos", "joint_vel", "root_pos",
    "root_quat_xyzw", "base_lin_vel", "base_ang_vel", "base_height", "foot_pos_body",
    "foot_vel_body", "foot_contact", "command_b", "torque",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_manifest(manifest_path: str | Path, *, require_styles: bool = True) -> dict:
    manifest_path = Path(manifest_path).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    if payload.get("schema") != "gogo_a1_pace_amp/v3":
        failures.append(f"manifest schema is {payload.get('schema')!r}")
    if int(payload.get("amp_state_dim", 0)) != 31:
        failures.append("manifest amp_state_dim is not 31")
    if int(payload.get("amp_transition_dim", 0)) != 62:
        failures.append("manifest amp_transition_dim is not 62")
    if float(payload.get("fps", 0.0)) != 50.0:
        failures.append("manifest fps is not 50.0")
    if payload.get("amp_state_source") != "actual_robot_state":
        failures.append("manifest amp_state_source is not actual_robot_state")
    if payload.get("joint_order") != [
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    ]:
        failures.append("manifest joint order does not match DreamWaQ A1 order")
    if payload.get("foot_order") != ["FL", "FR", "RL", "RR"]:
        failures.append("manifest foot order does not match DreamWaQ A1 order")

    records = payload.get("motions", [])
    motion_reports = []
    forward_displacements = []
    for record in records:
        name = str(record.get("name", ""))
        try:
            motion = load_replay_motion(manifest_path, sequence=name)
            with np.load(manifest_path.parent / str(record["output"]), allow_pickle=False) as loaded:
                for field in NUMERIC_FIELDS:
                    if not np.isfinite(loaded[field]).all():
                        raise ValueError(f"{field} contains non-finite values")
                expected_transition = np.concatenate((loaded["amp_state"][:-1], loaded["amp_state"][1:]), axis=1)
                transition_error = float(np.max(np.abs(loaded["amp_transition"] - expected_transition)))
                state_error = float(
                    np.max(
                        np.abs(
                            loaded["amp_state"]
                            - np.concatenate(
                                (
                                    loaded["joint_pos"], loaded["base_lin_vel"], loaded["base_ang_vel"],
                                    loaded["joint_vel"], loaded["base_height"][:, None],
                                ),
                                axis=1,
                            )
                        )
                    )
                )
                if transition_error > 1.0e-6:
                    raise ValueError(f"transition max error {transition_error}")
                if state_error > 1.0e-6:
                    raise ValueError(f"state max error {state_error}")
                displacement_x = float(loaded["root_pos"][-1, 0] - loaded["root_pos"][0, 0])
                if motion.style.startswith("forward"):
                    forward_displacements.append(displacement_x)
            motion_reports.append({"name": name, "style": motion.style, "passed": True, "frames": int(motion.joint_pos.shape[0])})
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            motion_reports.append({"name": name, "style": record.get("style"), "passed": False, "error": str(exc)})

    style_coverage = {style: bool(payload.get("styles", {}).get(style)) for style in REQUIRED_STYLES}
    missing_styles = [style for style, present in style_coverage.items() if not present]
    if require_styles and missing_styles:
        failures.append(f"missing required styles: {', '.join(missing_styles)}")
    if not forward_displacements or max(forward_displacements) <= 0.10:
        failures.append("no forward sequence has root x displacement greater than 0.10 m")

    report = {
        "schema": "gogo_a1_mpc_amp_replay_audit/v1",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "passed": not failures,
        "failure_count": len(failures),
        "failures": failures,
        "style_coverage": style_coverage,
        "forward_displacements_x": forward_displacements,
        "motions": motion_reports,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--allow-missing-styles", action="store_true")
    args = parser.parse_args()
    report = audit_manifest(args.dataset / "manifest.json", require_styles=not args.allow_missing_styles)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
