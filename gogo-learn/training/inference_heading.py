"""Inference-only heading PD outer loop, independent of Isaac and policy state."""

from __future__ import annotations

import math


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _wrap(angle: float) -> float:
    return math.remainder(angle, math.tau)


class HeadingPDController:
    """Integrate requested turn rate into a heading and damp measured world yaw.

    Inputs use radians and seconds. The output is a bounded policy yaw-rate
    command. Call ``update`` once per simulation control tick, not per render.
    """

    def __init__(self, kp: float = 1.0, kd: float = 0.2, max_yaw: float = 0.8):
        self.kp = _finite(kp, "kp")
        self.kd = _finite(kd, "kd")
        self.max_yaw = _finite(max_yaw, "max_yaw")
        if min(self.kp, self.kd, self.max_yaw) < 0.0:
            raise ValueError("kp, kd and max_yaw must be nonnegative")
        self.target_heading: float | None = None

    def reset(self, heading: float) -> None:
        """Discard the old target and anchor to the robot's current heading."""
        self.target_heading = _wrap(_finite(heading, "heading"))

    def update(
        self,
        heading: float,
        angular_z: float,
        requested_yaw_rate: float,
        dt: float,
        *,
        stop: bool = False,
    ) -> float:
        heading = _finite(heading, "heading")
        angular_z = _finite(angular_z, "angular_z")
        requested_yaw_rate = _finite(requested_yaw_rate, "requested_yaw_rate")
        dt = _finite(dt, "dt")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.target_heading is None or stop:
            self.reset(heading)
        if stop:
            return 0.0
        requested_yaw_rate = max(-self.max_yaw, min(self.max_yaw, requested_yaw_rate))
        increment = _finite(requested_yaw_rate * dt, "heading increment")
        self.target_heading = _wrap(self.target_heading + increment)
        error = _wrap(self.target_heading - _wrap(heading))
        output = _finite(self.kp * error - self.kd * angular_z, "yaw output")
        return max(-self.max_yaw, min(self.max_yaw, output))
