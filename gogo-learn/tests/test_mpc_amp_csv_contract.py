from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gogo_learn.dreamwaq.mpc_amp_dataset import (
    AMP_STATE_DIM,
    AMP_TRANSITION_DIM,
    build_transitions,
    load_mpc_csv,
    pack_mpc_amp_state,
)


def _write_csv(path: Path, *, frame_count: int = 3) -> None:
    fieldnames = [
        "time", "base_px", "base_py", "base_pz", "base_yaw", "base_pitch", "base_roll",
        "base_actual_px", "base_actual_py", "base_actual_pz",
        "base_actual_yaw", "base_actual_pitch", "base_actual_roll", "actual_state_valid",
        "root_lin_vel_bx", "root_lin_vel_by", "root_lin_vel_bz",
        "root_ang_vel_bx", "root_ang_vel_by", "root_ang_vel_bz",
        *[f"q{i}" for i in range(12)],
        *[f"dq{i}" for i in range(12)],
        *[f"q_actual{i}" for i in range(12)],
        *[f"dq_actual{i}" for i in range(12)],
        *[f"contact{i}" for i in range(4)],
        "cmd_vx", "cmd_vy", "cmd_wz",
        *[f"tau{i}" for i in range(12)],
        "gait_name",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for frame in range(frame_count):
            row = {name: 0.0 for name in fieldnames}
            row["time"] = frame * 0.02
            row["base_pz"] = 0.3
            row["base_actual_pz"] = 0.4
            row["actual_state_valid"] = 1.0
            row["root_lin_vel_bx"] = 0.25
            row["cmd_vx"] = 0.25
            row["gait_name"] = "trot"
            for index in range(12):
                row[f"q{index}"] = float(index + frame)
                row[f"dq{index}"] = float(100 + index)
                row[f"q_actual{index}"] = float(1000 + index + frame)
                row[f"dq_actual{index}"] = float(1100 + index)
                row[f"tau{index}"] = float(200 + index)
            writer.writerow(row)


class MpcAmpCsvContractTest(unittest.TestCase):
    def test_csv_record_is_packed_as_reference_31d_amp_state(self) -> None:
        record = {
            "joint_pos": np.arange(12, dtype=np.float32),
            "base_lin_vel_b": np.array([12.0, 13.0, 14.0], dtype=np.float32),
            "base_ang_vel_b": np.array([15.0, 16.0, 17.0], dtype=np.float32),
            "joint_vel": np.arange(18, 30, dtype=np.float32),
            "base_height": np.float32(30.0),
        }

        state = pack_mpc_amp_state(record)

        self.assertEqual(state.shape, (AMP_STATE_DIM,))
        np.testing.assert_array_equal(state, np.arange(31, dtype=np.float32))

    def test_transition_is_adjacent_frame_only(self) -> None:
        states = np.arange(3 * AMP_STATE_DIM, dtype=np.float32).reshape(3, AMP_STATE_DIM)

        transitions = build_transitions(states)

        self.assertEqual(transitions.shape, (2, AMP_TRANSITION_DIM))
        np.testing.assert_array_equal(transitions[0, :AMP_STATE_DIM], states[0])
        np.testing.assert_array_equal(transitions[0, AMP_STATE_DIM:], states[1])
        np.testing.assert_array_equal(transitions[1, :AMP_STATE_DIM], states[1])
        np.testing.assert_array_equal(transitions[1, AMP_STATE_DIM:], states[2])

    def test_csv_loader_reorders_ocs2_a1_joint_blocks_and_preserves_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forward_slow.csv"
            _write_csv(path)

            data = load_mpc_csv(path)

        self.assertEqual(data["joint_pos"].shape, (3, 12))
        np.testing.assert_array_equal(
            data["joint_pos"][0],
            np.array([1000, 1001, 1002, 1006, 1007, 1008, 1003, 1004, 1005, 1009, 1010, 1011], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            data["joint_pos_ref"][0],
            np.array([0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11], dtype=np.float32),
        )
        self.assertAlmostEqual(float(data["base_height"][0]), 0.4)
        self.assertAlmostEqual(float(data["base_height_ref"][0]), 0.3)
        self.assertEqual(data["amp_state"].shape, (3, AMP_STATE_DIM))
        self.assertEqual(data["torque"].shape, (3, 12))
        self.assertEqual(data["command_b"].shape, (3, 3))
        self.assertTrue(np.isfinite(data["amp_transition"]).all())

    def test_csv_loader_rejects_nonmonotonic_time_and_missing_required_column(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            _write_csv(path, frame_count=2)
            text = path.read_text(encoding="utf-8").replace("0.02", "0.0", 1)
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                load_mpc_csv(path)

            path = Path(directory) / "missing.csv"
            _write_csv(path, frame_count=2)
            text = path.read_text(encoding="utf-8").replace(",tau0", "", 1)
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tau0"):
                load_mpc_csv(path)


if __name__ == "__main__":
    unittest.main()
