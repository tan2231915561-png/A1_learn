"""Pure-Python command logic for held-key and fixed-velocity DreamWaQ inference."""

from __future__ import annotations

from collections.abc import Iterable


class HeldVelocityCommandController:
    """Ramp held-key commands or preserve a fixed command until stopped."""

    def __init__(
        self,
        *,
        initial: tuple[float, float, float] = (0.0, 0.0, 0.0),
        control_mode: str = "keyboard",
        x_step: float = 0.05,
        y_step: float = 0.05,
        yaw_step: float = 0.10,
        min_x: float = -0.25,
        max_x: float = 0.75,
        max_y: float = 0.35,
        max_yaw: float = 0.80,
        reference_caps: tuple[float, float, float] | None = None,
    ) -> None:
        if control_mode not in {"keyboard", "fixed"}:
            raise ValueError("control_mode must be 'keyboard' or 'fixed'")
        self.control_mode = control_mode
        self.x_step = abs(float(x_step))
        self.y_step = abs(float(y_step))
        self.yaw_step = abs(float(yaw_step))
        self.min_x = float(min_x)
        self.max_x = float(max_x)
        self.max_y = abs(float(max_y))
        self.max_yaw = abs(float(max_yaw))
        self.reference_caps = reference_caps
        self.command = [float(value) for value in initial]
        if len(self.command) != 3:
            raise ValueError("initial must contain x, y, and yaw")
        self.command = [
            self._clamp(self.command[0], self.min_x, self.max_x),
            self._clamp(self.command[1], -self.max_y, self.max_y),
            self._clamp(self.command[2], -self.max_yaw, self.max_yaw),
        ]

    @staticmethod
    def _clamp(value: float, lower: float, upper: float) -> float:
        return max(lower, min(upper, value))

    @staticmethod
    def _axis(
        current: float,
        held: set[str],
        positive_keys: set[str],
        negative_keys: set[str],
        step: float,
        lower: float,
        upper: float,
    ) -> float:
        positive = bool(held.intersection(positive_keys))
        negative = bool(held.intersection(negative_keys))
        if positive == negative:
            return 0.0
        direction = 1.0 if positive else -1.0
        return HeldVelocityCommandController._clamp(current + direction * step, lower, upper)

    def update(self, held_keys: Iterable[str]) -> tuple[float, float, float]:
        """Apply one control tick and return ``(lin_x, lin_y, yaw_z)``."""
        held = {str(key).upper() for key in held_keys}
        if "SPACE" in held:
            self.reset()
            return self.as_tuple()
        if self.control_mode == "fixed":
            return self.as_tuple()
        self.command[0] = self._axis(
            self.command[0], held, {"W", "UP"}, {"S", "DOWN"},
            self.x_step, self.min_x, self.max_x,
        )
        self.command[1] = self._axis(
            self.command[1], held, {"Q"}, {"E"}, self.y_step, -self.max_y, self.max_y,
        )
        self.command[2] = self._axis(
            self.command[2], held, {"A", "LEFT"}, {"D", "RIGHT"},
            self.yaw_step, -self.max_yaw, self.max_yaw,
        )
        return self.as_tuple()

    def reset(self) -> None:
        self.command[:] = [0.0, 0.0, 0.0]

    def as_tuple(self) -> tuple[float, float, float]:
        x, y, yaw = self.command
        if self.reference_caps is None:
            return x, y, yaw
        cap_x, cap_y, cap_yaw = self.reference_caps
        budget = max(1.0, abs(x) / cap_x + abs(y) / cap_y + abs(yaw) / cap_yaw)
        return x / budget, y / budget, yaw / budget


__all__ = ["HeldVelocityCommandController"]
