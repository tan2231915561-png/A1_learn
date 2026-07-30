from __future__ import annotations

from dataclasses import dataclass
import math

from .a1_interface import A1Interface, load_a1_interface


Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def _smoothstep(value: float) -> float:
    value = _clamp(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


@dataclass(frozen=True)
class MotionCommand:
    """Body-frame velocity command consumed by the open-loop gait generator."""

    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0

    @property
    def planar_norm(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def magnitude(self) -> float:
        return self.planar_norm + 0.35 * abs(self.yaw_rate)


@dataclass(frozen=True)
class DogGeometry:
    """Kinematic constants for assets/dog/dog.xml."""

    thigh_length: float = 0.070
    calf_length: float = 0.070
    hip_pitch_lateral_offset: float = 0.005
    front_hip_x: float = 0.075
    rear_hip_x: float = -0.075
    left_hip_y: float = 0.065
    right_hip_y: float = -0.065

    def hip_origin(self, leg: str) -> Vec3:
        x = self.front_hip_x if leg in {"FR", "FL"} else self.rear_hip_x
        y = self.left_hip_y if leg in {"FL", "RL"} else self.right_hip_y
        return (x, y, 0.0)

    def pitch_offset_y(self, leg: str) -> float:
        return self.hip_pitch_lateral_offset if leg in {"FL", "RL"} else -self.hip_pitch_lateral_offset


@dataclass(frozen=True)
class GaitParameters:
    """Open-loop position gait parameters for the small servo dog."""

    stance_fraction: float = 0.58
    max_step_x: float = 0.040
    max_step_y: float = 0.030
    min_swing_height: float = 0.018
    max_swing_height: float = 0.036
    command_deadband: float = 0.015
    max_vx: float = 0.18
    max_vy: float = 0.14
    max_yaw_rate: float = 1.20
    stride_scale: float = 1.0


@dataclass(frozen=True)
class LegJointTarget:
    hip_abduction: float
    hip_pitch: float
    knee: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.hip_abduction, self.hip_pitch, self.knee)


@dataclass(frozen=True)
class LegState:
    leg: str
    foot_position_hip: Vec3
    foot_position_body: Vec3
    joint_target: LegJointTarget


class PlanarLegKinematics:
    """Forward and inverse kinematics for one 3-DOF dog leg."""

    def __init__(self, geometry: DogGeometry, leg: str):
        self.geometry = geometry
        self.leg = leg
        self.pitch_offset_y = geometry.pitch_offset_y(leg)

    def forward(self, hip_abduction: float, hip_pitch: float, knee: float) -> Vec3:
        l1 = self.geometry.thigh_length
        l2 = self.geometry.calf_length
        x_plane = -l1 * math.sin(hip_pitch) - l2 * math.sin(hip_pitch + knee)
        z_plane = -l1 * math.cos(hip_pitch) - l2 * math.cos(hip_pitch + knee)

        cos_abd = math.cos(hip_abduction)
        sin_abd = math.sin(hip_abduction)
        y = cos_abd * self.pitch_offset_y - sin_abd * z_plane
        z = sin_abd * self.pitch_offset_y + cos_abd * z_plane
        return (x_plane, y, z)

    def inverse(
        self,
        foot_position_hip: Vec3,
        nominal: LegJointTarget,
        limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    ) -> LegJointTarget:
        x, y, z = foot_position_hip
        hip_abduction = self._solve_abduction(y, z, nominal.hip_abduction)
        sin_abd = math.sin(hip_abduction)
        cos_abd = math.cos(hip_abduction)
        z_plane = -sin_abd * y + cos_abd * z

        hip_pitch, knee = self._solve_planar_pitch_knee(x, z_plane)
        return LegJointTarget(
            hip_abduction=_clamp(hip_abduction, *limits[0]),
            hip_pitch=_clamp(hip_pitch, *limits[1]),
            knee=_clamp(knee, *limits[2]),
        )

    def _solve_abduction(self, y: float, z: float, nominal_abduction: float) -> float:
        radius = max(math.hypot(y, z), 1.0e-8)
        ratio = _clamp(self.pitch_offset_y / radius, -1.0, 1.0)
        base_angle = math.atan2(z, y)
        delta = math.acos(ratio)
        candidates = (base_angle + delta, base_angle - delta)

        def candidate_score(angle: float) -> tuple[int, float]:
            local_z = -math.sin(angle) * y + math.cos(angle) * z
            above_or_folded = 1 if local_z >= -1.0e-5 else 0
            return (above_or_folded, abs(angle - nominal_abduction))

        return min(candidates, key=candidate_score)

    def _solve_planar_pitch_knee(self, x: float, z: float) -> tuple[float, float]:
        l1 = self.geometry.thigh_length
        l2 = self.geometry.calf_length
        x_std = -x
        z_std = -z
        distance = math.hypot(x_std, z_std)
        min_reach = abs(l1 - l2) + 1.0e-6
        max_reach = l1 + l2 - 1.0e-6
        if distance < min_reach:
            scale = min_reach / max(distance, 1.0e-8)
            x_std *= scale
            z_std *= scale
            distance = min_reach
        elif distance > max_reach:
            scale = max_reach / distance
            x_std *= scale
            z_std *= scale
            distance = max_reach

        cos_knee = _clamp((distance * distance - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -1.0, 1.0)
        knee = -math.acos(cos_knee)
        theta = math.atan2(z_std, x_std) - math.atan2(l2 * math.sin(knee), l1 + l2 * math.cos(knee))
        hip_pitch = theta - 0.5 * math.pi
        return hip_pitch, knee


class JointTargetRateLimiter:
    def __init__(self, initial_targets: tuple[float, ...], rate_limit_rad_per_s: float | None):
        self.targets = tuple(float(value) for value in initial_targets)
        self.rate_limit_rad_per_s = rate_limit_rad_per_s

    def reset(self, targets: tuple[float, ...]) -> None:
        self.targets = tuple(float(value) for value in targets)

    def apply(self, desired_targets: tuple[float, ...], dt: float) -> tuple[float, ...]:
        if self.rate_limit_rad_per_s is None or self.rate_limit_rad_per_s <= 0.0 or dt <= 0.0:
            self.targets = tuple(float(value) for value in desired_targets)
            return self.targets

        max_delta = self.rate_limit_rad_per_s * dt
        limited = []
        for current, desired in zip(self.targets, desired_targets):
            delta = _clamp(float(desired) - current, -max_delta, max_delta)
            limited.append(current + delta)
        self.targets = tuple(limited)
        return self.targets


class OpenLoopPositionController:
    """Pure joint-position controller for the custom MJCF dog.

    The controller takes a body-frame command `(vx, vy, yaw_rate)` and returns
    12 joint position targets in the configured interface order. It does not
    use velocity feedback or torque control.
    """

    def __init__(
        self,
        interface: A1Interface,
        geometry: DogGeometry | None = None,
        gait: GaitParameters | None = None,
        rate_limit_rad_per_s: float | None = 6.0,
    ):
        self.interface = interface
        self.geometry = geometry or DogGeometry()
        self.gait = gait or GaitParameters()
        self.phase = 0.0
        self.leg_kinematics = {
            leg: PlanarLegKinematics(self.geometry, leg) for leg in ("FR", "FL", "RR", "RL")
        }
        self._nominal_by_leg = self._build_nominal_by_leg()
        self._limits_by_leg = self._build_limits_by_leg()
        self._rate_limiter = JointTargetRateLimiter(interface.nominal_positions, rate_limit_rad_per_s)

    @classmethod
    def from_config(
        cls,
        path: str = "configs/a1_interface.toml",
        *,
        geometry: DogGeometry | None = None,
        gait: GaitParameters | None = None,
        rate_limit_rad_per_s: float | None = 6.0,
    ) -> OpenLoopPositionController:
        return cls(load_a1_interface(path), geometry=geometry, gait=gait, rate_limit_rad_per_s=rate_limit_rad_per_s)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self.interface.joint_names

    @property
    def nominal_targets(self) -> tuple[float, ...]:
        return self.interface.nominal_positions

    def reset(self, phase: float = 0.0) -> None:
        self.phase = phase % 1.0
        self._rate_limiter.reset(self.nominal_targets)

    def advance(self, dt: float, command: MotionCommand) -> tuple[float, ...]:
        command = self._clamp_command(command)
        if self._is_active(command):
            self.phase = (self.phase + self.gait_frequency(command) * max(dt, 0.0)) % 1.0
        else:
            self.phase = 0.0
        desired = self.joint_targets_at_phase(self.phase, command)
        return self._rate_limiter.apply(desired, dt)

    def gait_frequency(self, command: MotionCommand) -> float:
        frequency = self.interface.gait_f_min_hz + self.interface.gait_frequency_gain * command.magnitude
        return _clamp(frequency, self.interface.gait_f_min_hz, self.interface.gait_f_max_hz)

    def joint_targets_at_phase(self, phase: float, command: MotionCommand) -> tuple[float, ...]:
        states = self.leg_states_at_phase(phase, command)
        targets_by_leg = {state.leg: state.joint_target for state in states}
        values: list[float] = []
        for joint in self.interface.joints:
            target = targets_by_leg[joint.leg]
            if joint.kind == "hip":
                values.append(_clamp(target.hip_abduction, joint.limit_lower, joint.limit_upper))
            elif joint.kind == "thigh":
                values.append(_clamp(target.hip_pitch, joint.limit_lower, joint.limit_upper))
            elif joint.kind == "calf":
                values.append(_clamp(target.knee, joint.limit_lower, joint.limit_upper))
            else:
                raise ValueError(f"unsupported joint kind {joint.kind!r}")
        return tuple(values)

    def leg_states_at_phase(self, phase: float, command: MotionCommand) -> tuple[LegState, ...]:
        command = self._clamp_command(command)
        if not self._is_active(command):
            return tuple(self._nominal_leg_state(leg) for leg in ("FR", "FL", "RR", "RL"))

        frequency = self.gait_frequency(command)
        states = []
        for leg in ("FR", "FL", "RR", "RL"):
            leg_phase = (phase + self.interface.leg_phase_offsets[leg]) % 1.0
            foot_hip = self._foot_position_for_leg(leg, leg_phase, command, frequency)
            hip_origin = self.geometry.hip_origin(leg)
            foot_body = (
                hip_origin[0] + foot_hip[0],
                hip_origin[1] + foot_hip[1],
                hip_origin[2] + foot_hip[2],
            )
            joint_target = self.leg_kinematics[leg].inverse(
                foot_hip,
                self._nominal_by_leg[leg],
                self._limits_by_leg[leg],
            )
            states.append(LegState(leg, foot_hip, foot_body, joint_target))
        return tuple(states)

    def _build_nominal_by_leg(self) -> dict[str, LegJointTarget]:
        by_leg: dict[str, dict[str, float]] = {}
        for joint in self.interface.joints:
            by_leg.setdefault(joint.leg, {})[joint.kind] = joint.nominal_position
        return {
            leg: LegJointTarget(values["hip"], values["thigh"], values["calf"])
            for leg, values in by_leg.items()
        }

    def _build_limits_by_leg(self) -> dict[str, tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
        by_leg: dict[str, dict[str, tuple[float, float]]] = {}
        for joint in self.interface.joints:
            by_leg.setdefault(joint.leg, {})[joint.kind] = (joint.limit_lower, joint.limit_upper)
        return {
            leg: (values["hip"], values["thigh"], values["calf"])
            for leg, values in by_leg.items()
        }

    def _nominal_leg_state(self, leg: str) -> LegState:
        joint_target = self._nominal_by_leg[leg]
        foot_hip = self.leg_kinematics[leg].forward(*joint_target.as_tuple())
        hip_origin = self.geometry.hip_origin(leg)
        foot_body = (
            hip_origin[0] + foot_hip[0],
            hip_origin[1] + foot_hip[1],
            hip_origin[2] + foot_hip[2],
        )
        return LegState(leg, foot_hip, foot_body, joint_target)

    def _foot_position_for_leg(
        self,
        leg: str,
        leg_phase: float,
        command: MotionCommand,
        frequency: float,
    ) -> Vec3:
        nominal = self._nominal_leg_state(leg).foot_position_hip
        stride_x, stride_y = self._stride_for_leg(leg, command, frequency)
        stance_fraction = _clamp(self.gait.stance_fraction, 0.50, 0.85)

        if leg_phase < stance_fraction:
            progress = leg_phase / stance_fraction
            stride_alpha = 0.5 - progress
            lift = 0.0
        else:
            progress = (leg_phase - stance_fraction) / max(1.0 - stance_fraction, 1.0e-6)
            stride_alpha = -0.5 + _smoothstep(progress)
            lift = self._swing_height(command) * math.sin(math.pi * _clamp(progress, 0.0, 1.0))

        return (
            nominal[0] + stride_alpha * stride_x,
            nominal[1] + stride_alpha * stride_y,
            nominal[2] + lift,
        )

    def _stride_for_leg(self, leg: str, command: MotionCommand, frequency: float) -> Vec2:
        hip_origin = self.geometry.hip_origin(leg)
        nominal_foot = self._nominal_leg_state(leg).foot_position_hip
        foot_body_x = hip_origin[0] + nominal_foot[0]
        foot_body_y = hip_origin[1] + nominal_foot[1]

        foot_velocity_x = -(command.vx - command.yaw_rate * foot_body_y)
        foot_velocity_y = -(command.vy + command.yaw_rate * foot_body_x)
        stance_time = self.gait.stance_fraction / max(frequency, 1.0e-6)
        stride_x = foot_velocity_x * stance_time * self.gait.stride_scale
        stride_y = foot_velocity_y * stance_time * self.gait.stride_scale
        return (
            _clamp(stride_x, -self.gait.max_step_x, self.gait.max_step_x),
            _clamp(stride_y, -self.gait.max_step_y, self.gait.max_step_y),
        )

    def _swing_height(self, command: MotionCommand) -> float:
        normalized = _clamp(command.magnitude / 0.25, 0.0, 1.0)
        return self.gait.min_swing_height + (self.gait.max_swing_height - self.gait.min_swing_height) * normalized

    def _is_active(self, command: MotionCommand) -> bool:
        return command.magnitude >= self.gait.command_deadband

    def _clamp_command(self, command: MotionCommand) -> MotionCommand:
        return MotionCommand(
            vx=_clamp(command.vx, -self.gait.max_vx, self.gait.max_vx),
            vy=_clamp(command.vy, -self.gait.max_vy, self.gait.max_vy),
            yaw_rate=_clamp(command.yaw_rate, -self.gait.max_yaw_rate, self.gait.max_yaw_rate),
        )
