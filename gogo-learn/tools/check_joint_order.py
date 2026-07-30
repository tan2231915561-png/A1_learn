#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gogo_learn import load_a1_interface
from gogo_learn.mjcf import parse_bodies as parse_mjcf_bodies
from gogo_learn.mjcf import parse_hinge_joints
from gogo_learn.mjcf import parse_sites as parse_mjcf_sites
from gogo_learn.urdf import parse_links, parse_revolute_joints


def _nearly_equal(left: float, right: float, eps: float = 1e-9) -> bool:
    return abs(left - right) <= eps


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate quadruped joint order and limits against URDF/MJCF.")
    parser.add_argument("--config", default="configs/a1_interface.toml", help="A1 interface TOML")
    parser.add_argument("--asset", default=None, help="Override robot asset path")
    parser.add_argument("--urdf", default=None, help="Deprecated alias for --asset")
    args = parser.parse_args()

    interface = load_a1_interface(args.config)
    asset_override = args.asset or args.urdf
    asset_path = Path(asset_override) if asset_override else interface.asset_path

    if interface.asset_format == "mjcf":
        asset_joints = parse_hinge_joints(asset_path)
        asset_bodies = set(parse_mjcf_bodies(asset_path))
        asset_sites = set(parse_mjcf_sites(asset_path))
        asset_label = "mjcf"
    elif interface.asset_format == "urdf":
        asset_joints = parse_revolute_joints(asset_path)
        asset_bodies = set(parse_links(asset_path))
        asset_sites = set()
        asset_label = "urdf"
    else:
        raise ValueError(f"unsupported asset_format={interface.asset_format!r}")

    asset_by_name = {joint.name: joint for joint in asset_joints}
    missing = [name for name in interface.joint_names if name not in asset_by_name]
    extra = [joint.name for joint in asset_joints if joint.name not in set(interface.joint_names)]

    errors: list[str] = []
    if missing:
        errors.append(f"missing joints in {asset_label}: {missing}")
    if extra:
        errors.append(f"unexpected actuated joints in {asset_label}: {extra}")

    for spec in interface.joints:
        joint = asset_by_name.get(spec.name)
        if joint is None:
            continue
        if joint.axis != spec.axis:
            errors.append(f"{spec.name} axis mismatch: config={spec.axis} {asset_label}={joint.axis}")
        for attr, expected, actual in (
            ("limit_lower", spec.limit_lower, joint.lower),
            ("limit_upper", spec.limit_upper, joint.upper),
            ("effort_limit", spec.effort_limit, joint.effort),
            ("velocity_limit", spec.velocity_limit, joint.velocity),
        ):
            if not _nearly_equal(expected, actual):
                errors.append(f"{spec.name} {attr} mismatch: config={expected} {asset_label}={actual}")

    missing_feet = [link for link in interface.foot_links if link not in asset_bodies]
    if missing_feet:
        errors.append(f"missing foot bodies/links in {asset_label}: {missing_feet}")
    asset_frames = asset_bodies | asset_sites
    for frame_name, frame_value in (("base_link", interface.base_link), ("imu_link", interface.imu_link)):
        if frame_value not in asset_frames:
            errors.append(f"missing {frame_name} in {asset_label}: {frame_value}")

    print(f"interface: {interface.name} {interface.version}")
    print(f"{asset_label}: {asset_path}")
    print(f"configured joint order: {', '.join(interface.joint_names)}")
    print(f"{asset_label} joint order:     {', '.join(joint.name for joint in asset_joints)}")
    print("index mapping:")
    for index, name in enumerate(interface.joint_names):
        asset_index = next(i for i, joint in enumerate(asset_joints) if joint.name == name)
        print(f"  {index:02d} config -> {asset_index:02d} {asset_label}: {name}")

    if errors:
        print("validation failed:")
        for error in errors:
            print(f"  - {error}")
        return 1

    print("validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
