from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib


def _resolve_asset_path(config_path: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path

    cwd_relative = path
    if cwd_relative.exists():
        return cwd_relative

    repo_relative = config_path.parent.parent / path
    if repo_relative.exists():
        return repo_relative

    return path


@dataclass(frozen=True)
class JointSpec:
    name: str
    leg: str
    kind: str
    axis: tuple[float, float, float]
    limit_lower: float
    limit_upper: float
    effort_limit: float
    velocity_limit: float
    nominal_position: float
    action_scale: float
    kp: float
    kd: float


@dataclass(frozen=True)
class A1Interface:
    name: str
    version: str
    asset_path: Path
    asset_format: str
    base_link: str
    imu_link: str
    joint_order_note: str
    action_size: int
    student_observation_size: int
    joints: tuple[JointSpec, ...]
    foot_links: tuple[str, ...]
    leg_phase_offsets: dict[str, float]
    gait_frequency_formula: str
    gait_f_min_hz: float
    gait_f_max_hz: float
    gait_frequency_gain: float
    policy_output_min: float
    policy_output_max: float

    @property
    def urdf_path(self) -> Path:
        return self.asset_path

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(joint.name for joint in self.joints)

    @property
    def nominal_positions(self) -> tuple[float, ...]:
        return tuple(joint.nominal_position for joint in self.joints)

    @property
    def action_scales(self) -> tuple[float, ...]:
        return tuple(joint.action_scale for joint in self.joints)

    @property
    def lower_limits(self) -> tuple[float, ...]:
        return tuple(joint.limit_lower for joint in self.joints)

    @property
    def upper_limits(self) -> tuple[float, ...]:
        return tuple(joint.limit_upper for joint in self.joints)

    def validate(self) -> None:
        if len(self.joints) != 12:
            raise ValueError(f"quadruped interface must define 12 joints, got {len(self.joints)}")
        if self.action_size != len(self.joints):
            raise ValueError(f"action_size={self.action_size} does not match joints={len(self.joints)}")
        if self.student_observation_size != 47:
            raise ValueError(f"student observation size must be 47, got {self.student_observation_size}")
        if self.asset_format not in {"urdf", "mjcf"}:
            raise ValueError(f"unsupported asset_format={self.asset_format!r}")

        names = self.joint_names
        if len(set(names)) != len(names):
            raise ValueError("joint names must be unique")

        expected_leg_kinds = ("hip", "thigh", "calf")
        for leg in ("FR", "FL", "RR", "RL"):
            leg_joints = [joint for joint in self.joints if joint.leg == leg]
            kinds = tuple(joint.kind for joint in leg_joints)
            if kinds != expected_leg_kinds:
                raise ValueError(f"{leg} joint order must be {expected_leg_kinds}, got {kinds}")

        for joint in self.joints:
            if joint.limit_lower >= joint.limit_upper:
                raise ValueError(f"{joint.name} has invalid limits")
            if not joint.limit_lower <= joint.nominal_position <= joint.limit_upper:
                raise ValueError(f"{joint.name} nominal position is outside limits")
            if joint.action_scale <= 0.0:
                raise ValueError(f"{joint.name} action_scale must be positive")
            if joint.effort_limit <= 0.0 or joint.velocity_limit <= 0.0:
                raise ValueError(f"{joint.name} effort/velocity limits must be positive")

        trot_pairs = {
            self.leg_phase_offsets["FL"],
            self.leg_phase_offsets["RR"],
        }
        opposite_pairs = {
            self.leg_phase_offsets["FR"],
            self.leg_phase_offsets["RL"],
        }
        if trot_pairs != {0.0} or opposite_pairs != {0.5}:
            raise ValueError("trot phase offsets must be FL/RR=0.0 and FR/RL=0.5")
        if self.gait_f_min_hz <= 0.0 or self.gait_f_min_hz > self.gait_f_max_hz:
            raise ValueError("gait phase frequency bounds must be positive and ordered")
        if self.gait_frequency_gain < 0.0:
            raise ValueError("gait phase frequency gain must be non-negative")

    def apply_action(self, policy_output: list[float] | tuple[float, ...]) -> tuple[float, ...]:
        if len(policy_output) != self.action_size:
            raise ValueError(f"expected {self.action_size} policy outputs, got {len(policy_output)}")

        q_targets: list[float] = []
        for value, joint in zip(policy_output, self.joints):
            clamped_action = min(max(float(value), self.policy_output_min), self.policy_output_max)
            q_target = joint.nominal_position + joint.action_scale * clamped_action
            q_target = min(max(q_target, joint.limit_lower), joint.limit_upper)
            q_targets.append(q_target)
        return tuple(q_targets)


def load_a1_interface(path: str | Path = "configs/a1_interface.toml") -> A1Interface:
    config_path = Path(path)
    with config_path.open("rb") as file:
        raw = tomllib.load(file)

    joints = tuple(
        JointSpec(
            name=item["name"],
            leg=item["leg"],
            kind=item["kind"],
            axis=tuple(float(v) for v in item["axis"]),
            limit_lower=float(item["limit_lower"]),
            limit_upper=float(item["limit_upper"]),
            effort_limit=float(item["effort_limit"]),
            velocity_limit=float(item["velocity_limit"]),
            nominal_position=float(item["nominal_position"]),
            action_scale=float(item["action_scale"]),
            kp=float(item["kp"]),
            kd=float(item["kd"]),
        )
        for item in raw["joints"]
    )

    raw_asset_path = raw["robot"].get("asset_path", raw["robot"].get("urdf_path", ""))
    interface = A1Interface(
        name=raw["robot"]["name"],
        version=raw["interface"]["version"],
        asset_path=_resolve_asset_path(config_path, raw_asset_path),
        asset_format=raw["robot"].get("asset_format", "urdf").lower(),
        base_link=raw["robot"]["base_link"],
        imu_link=raw["robot"]["imu_link"],
        joint_order_note=raw["interface"]["joint_order_note"],
        action_size=int(raw["interface"]["action_size"]),
        student_observation_size=int(raw["interface"]["student_observation_size"]),
        joints=joints,
        foot_links=tuple(item["foot_link"] for item in raw["legs"]),
        leg_phase_offsets={item["name"]: float(item["phase_offset"]) for item in raw["legs"]},
        gait_frequency_formula=raw["gait_phase"]["frequency_formula"],
        gait_f_min_hz=float(raw["gait_phase"]["f_min_hz"]),
        gait_f_max_hz=float(raw["gait_phase"]["f_max_hz"]),
        gait_frequency_gain=float(raw["gait_phase"]["frequency_gain"]),
        policy_output_min=float(raw["actuation"]["policy_output_min"]),
        policy_output_max=float(raw["actuation"]["policy_output_max"]),
    )
    interface.validate()
    return interface
