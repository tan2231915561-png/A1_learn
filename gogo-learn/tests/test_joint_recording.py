from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gogo_learn.joint_recording import JointTorqueVelocityCsvRecorder, parse_env_id_list


class _FakeSlice:
    def __init__(self, values):
        self._values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self._values


class _FakeMatrix:
    def __init__(self, rows):
        self._rows = rows

    def __getitem__(self, key):
        env_id, joint_ids = key
        return _FakeSlice([self._rows[env_id][joint_id] for joint_id in joint_ids])


class _FakeRobot:
    class data:
        joint_vel = _FakeMatrix([[float(value) for value in range(12)], [float(value + 12) for value in range(12)]])
        applied_torque = _FakeMatrix([[float(value + 24) for value in range(12)], [float(value + 36) for value in range(12)]])
        computed_torque = _FakeMatrix([[float(value + 48) for value in range(12)], [float(value + 60) for value in range(12)]])


class JointRecordingTest(unittest.TestCase):
    def test_parse_env_id_list(self) -> None:
        self.assertEqual(parse_env_id_list("all", 3), [0, 1, 2])
        self.assertEqual(parse_env_id_list("first", 3), [0])
        self.assertEqual(parse_env_id_list("0,2", 3), [0, 2])

    def test_joint_torque_velocity_csv_recorder(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "joint_telemetry.csv"
            joint_names = [f"j{index}" for index in range(12)]
            recorder = JointTorqueVelocityCsvRecorder(path, range(12), joint_names, env_ids=[1])

            recorder.record(0, _FakeRobot(), time_s=0.02)
            recorder.close()

            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines[0].startswith("step,env_id,time_s,j0_vel_rad_s"))
            self.assertIn("j11_computed_torque_nm", lines[0])
            self.assertEqual(
                lines[1].split(","),
                [
                    "0",
                    "1",
                    "0.02",
                    *[f"{float(value)}" for value in range(12, 24)],
                    *[f"{float(value)}" for value in range(36, 48)],
                    *[f"{float(value)}" for value in range(60, 72)],
                ],
            )


if __name__ == "__main__":
    unittest.main()
