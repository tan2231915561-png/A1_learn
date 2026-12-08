from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class MjcfJoint:
    name: str
    joint_type: str
    axis: tuple[float, float, float]
    lower: float
    upper: float
    effort: float
    velocity: float


def _parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in value.split())


def _actuator_limits(root: ET.Element) -> dict[str, float]:
    limits: dict[str, float] = {}
    actuator_root = root.find("actuator")
    if actuator_root is None:
        return limits

    for actuator in actuator_root:
        joint_name = actuator.attrib.get("joint")
        force_range = actuator.attrib.get("forcerange")
        if not joint_name or force_range is None:
            continue
        lower, upper = _parse_floats(force_range)
        limits[joint_name] = max(abs(lower), abs(upper))
    return limits


def parse_hinge_joints(path: str | Path, default_velocity: float = 7.0) -> tuple[MjcfJoint, ...]:
    root = ET.parse(path).getroot()
    effort_by_joint = _actuator_limits(root)
    joints: list[MjcfJoint] = []

    for joint in root.findall(".//joint"):
        joint_type = joint.attrib.get("type", "hinge")
        name = joint.attrib.get("name")
        if joint_type != "hinge" or name is None:
            continue

        axis = tuple(_parse_floats(joint.attrib.get("axis", "0 0 1")))
        joint_range = joint.attrib.get("range")
        if joint_range is None:
            raise ValueError(f"{name} has no range attribute")
        lower, upper = _parse_floats(joint_range)

        joints.append(
            MjcfJoint(
                name=name,
                joint_type=joint_type,
                axis=axis,
                lower=lower,
                upper=upper,
                effort=effort_by_joint.get(name, 0.0),
                velocity=default_velocity,
            )
        )

    return tuple(joints)


def parse_bodies(path: str | Path) -> tuple[str, ...]:
    root = ET.parse(path).getroot()
    return tuple(body.attrib["name"] for body in root.findall(".//body") if "name" in body.attrib)


def parse_sites(path: str | Path) -> tuple[str, ...]:
    root = ET.parse(path).getroot()
    return tuple(site.attrib["name"] for site in root.findall(".//site") if "name" in site.attrib)
