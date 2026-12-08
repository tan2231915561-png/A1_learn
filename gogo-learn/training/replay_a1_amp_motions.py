#!/usr/bin/env python3
"""审核已按当前 A1 FK 生成的 AMP 参考动作。"""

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

from gogo_learn.dreamwaq.amp_motion import AMP_JOINT_ORDER, audit_foot_kinematics


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data/amp/a1_pace_v1")
    parser.add_argument(
        "--report",
        type=Path,
        default=REPO_ROOT.parent / "outputs/amp_reviews/review_1_data.json",
    )
    args = parser.parse_args()

    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tuple(manifest.get("joint_order", ())) != AMP_JOINT_ORDER:
        raise ValueError("manifest joint_order does not match AMP_JOINT_ORDER")
    if float(manifest.get("fps", 0.0)) != 50.0:
        raise ValueError("manifest fps must be 50.0")

    stand_path = args.dataset / manifest["styles"]["stand"][0]
    stand = np.load(stand_path)
    stand_feet = stand["foot_pos_body"]
    stand_front_width = float((stand_feet[:, 0, 1] - stand_feet[:, 1, 1]).mean())
    stand_rear_width = float((stand_feet[:, 2, 1] - stand_feet[:, 3, 1]).mean())

    motion_reports = {}
    for style, filenames in manifest["styles"].items():
        for filename in filenames:
            path = args.dataset / filename
            data = np.load(path)
            result = audit_foot_kinematics(
                data["foot_pos_body"],
                root_height=data["root_height"],
                reference_front_width=stand_front_width,
                reference_rear_width=stand_rear_width,
            )
            result.update(
                {
                    "style": style,
                    "frames": int(data["joint_pos"].shape[0]),
                    "fps": float(data["fps"]),
                    "sha256": sha256(path),
                }
            )
            motion_reports[Path(filename).stem] = result

    if manifest.get("omnidirectional_coverage", False):
        required_pilot_styles = (
            "stand",
            "forward_slow",
            "forward_medium",
            "forward_fast",
            "backward",
            "lateral_left",
            "lateral_right",
            "turn_left",
            "turn_right",
            "mixed_left",
            "mixed_right",
        )
    else:
        required_pilot_styles = ("stand", "pace", "trot", "left_turn", "right_turn")
    style_coverage = {style: bool(manifest["styles"].get(style)) for style in required_pilot_styles}
    all_motions_pass = all(report["passed"] for report in motion_reports.values())
    pilot_coverage_pass = all(style_coverage.values())
    report = {
        "schema": "gogo_a1_pace_amp_review/v1",
        "review": "data_and_physics_contract",
        "passed": bool(all_motions_pass and pilot_coverage_pass),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "stand_front_width": stand_front_width,
        "stand_rear_width": stand_rear_width,
        "style_coverage": style_coverage,
        "omnidirectional_coverage": bool(manifest.get("omnidirectional_coverage", False)),
        "all_motions_pass": all_motions_pass,
        "motions": motion_reports,
        "excluded": manifest.get("excluded", []),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
