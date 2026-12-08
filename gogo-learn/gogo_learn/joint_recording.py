from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence


def default_joint_record_path(prefix: str = "joint_telemetry", root: str | Path = "teleop_logs") -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_prefix = prefix.replace("/", "_")
    return Path(root) / f"{safe_prefix}_{timestamp}.csv"


def parse_env_id_list(value: str | None, num_envs: int) -> list[int]:
    if value is None or value.strip() == "" or value.strip().lower() == "all":
        return list(range(num_envs))
    if value.strip().lower() in {"first", "env0"}:
        return [0]

    env_ids = [int(item.strip()) for item in value.split(",") if item.strip()]
    invalid = [env_id for env_id in env_ids if env_id < 0 or env_id >= num_envs]
    if invalid:
        raise ValueError(f"invalid env ids {invalid}; expected values in [0, {num_envs})")
    return env_ids


class JointTorqueVelocityCsvRecorder:
    """Write per-step joint velocity and actuator torque telemetry from IsaacLab articulation data."""

    def __init__(
        self,
        path: str | Path,
        joint_ids: Sequence[int],
        joint_names: Sequence[str],
        *,
        env_ids: Sequence[int] | None = None,
        record_every: int = 1,
        include_computed_torque: bool = True,
        flush_every: int = 120,
    ) -> None:
        if len(joint_ids) != len(joint_names):
            raise ValueError(f"joint_ids/joint_names length mismatch: {len(joint_ids)} != {len(joint_names)}")

        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.joint_ids = [int(joint_id) for joint_id in joint_ids]
        self.joint_names = list(joint_names)
        self.env_ids = [0] if env_ids is None else [int(env_id) for env_id in env_ids]
        self.record_every = max(1, int(record_every))
        self.include_computed_torque = include_computed_torque
        self.flush_every = max(1, int(flush_every))
        self._rows_written = 0
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self._header())

    def _header(self) -> list[str]:
        header = ["step", "env_id", "time_s"]
        header += [f"{name}_vel_rad_s" for name in self.joint_names]
        header += [f"{name}_applied_torque_nm" for name in self.joint_names]
        if self.include_computed_torque:
            header += [f"{name}_computed_torque_nm" for name in self.joint_names]
        return header

    def record(self, step: int, robot: Any, *, time_s: float | None = None) -> None:
        if step % self.record_every != 0:
            return

        data = robot.data
        for env_id in self.env_ids:
            row = [
                int(step),
                int(env_id),
                "" if time_s is None else round(float(time_s), 6),
            ]
            row += self._rounded_values(data.joint_vel[env_id, self.joint_ids])
            row += self._rounded_values(getattr(data, "applied_torque", None), env_id)
            if self.include_computed_torque:
                row += self._rounded_values(getattr(data, "computed_torque", None), env_id)
            self._writer.writerow(row)
            self._rows_written += 1

        if self._rows_written % self.flush_every == 0:
            self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self) -> "JointTorqueVelocityCsvRecorder":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def _rounded_values(self, values: Any, env_id: int | None = None) -> list[float | str]:
        if values is None:
            return [""] * len(self.joint_names)
        if env_id is not None:
            values = values[env_id, self.joint_ids]
        return [round(float(value), 8) for value in self._to_list(values)]

    @staticmethod
    def _to_list(values: Any) -> list[Any]:
        if hasattr(values, "detach"):
            values = values.detach().cpu()
        if hasattr(values, "tolist"):
            values = values.tolist()
        if isinstance(values, tuple):
            values = list(values)
        if not isinstance(values, list):
            values = [values]
        return values
