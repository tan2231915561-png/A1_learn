from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class UrdfJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    axis: tuple[float, float, float]
    lower: float
    upper: float
    effort: float
    velocity: float


def parse_revolute_joints(path: str | Path) -> tuple[UrdfJoint, ...]:
    root = ET.parse(path).getroot()
    joints: list[UrdfJoint] = []

    for joint in root.findall("joint"):
        joint_type = joint.attrib.get("type", "")
        if joint_type not in {"revolute", "continuous"}:
            continue

        limit = joint.find("limit")
        if limit is None:
            raise ValueError(f"{joint.attrib.get('name', '<unnamed>')} has no limit tag")

        axis = joint.find("axis")
        parent = joint.find("parent")
        child = joint.find("child")
        if axis is None or parent is None or child is None:
            raise ValueError(f"{joint.attrib.get('name', '<unnamed>')} is missing axis/parent/child")

        joints.append(
            UrdfJoint(
                name=joint.attrib["name"],
                joint_type=joint_type,
                parent=parent.attrib["link"],
                child=child.attrib["link"],
                axis=tuple(float(v) for v in axis.attrib["xyz"].split()),
                lower=float(limit.attrib["lower"]),
                upper=float(limit.attrib["upper"]),
                effort=float(limit.attrib["effort"]),
                velocity=float(limit.attrib["velocity"]),
            )
        )

    return tuple(joints)


def parse_links(path: str | Path) -> tuple[str, ...]:
    root = ET.parse(path).getroot()
    return tuple(link.attrib["name"] for link in root.findall("link"))
