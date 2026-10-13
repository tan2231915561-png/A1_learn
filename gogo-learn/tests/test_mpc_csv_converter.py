from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gogo_learn.dreamwaq.mpc_amp_dataset import (
    AMP_STATE_DIM,
    AMP_TRANSITION_DIM,
    build_motion_arrays,
    load_mpc_csv,
    save_motion_npz,
)


def _write_csv(path: Path, frame_count: int = 4) -> None:
    fields = [
        "time", "base_px", "base_py", "base_pz", "base_yaw", "base_pitch", "base_roll",
        "base_actual_px", "base_actual_py", "base_actual_pz",
        "base_actual_yaw", "base_actual_pitch", "base_actual_roll", "actual_state_valid",
        "root_lin_vel_bx", "root_lin_vel_by", "root_lin_vel_bz",
        "root_ang_vel_bx", "root_ang_vel_by", "root_ang_vel_bz",
        *[f"q{i}" for i in range(12)], *[f"dq{i}" for i in range(12)],
        *[f"q_actual{i}" for i in range(12)], *[f"dq_actual{i}" for i in range(12)],
        *[f"contact{i}" for i in range(4)], "cmd_vx", "cmd_vy", "cmd_wz",
        *[f"tau{i}" for i in range(12)], "gait_name",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for frame in range(frame_count):
            row = {field: 0.0 for field in fields}
            row["time"] = frame * 0.02
            row["base_pz"] = 0.3
            row["base_actual_pz"] = 0.4
            row["actual_state_valid"] = 1.0
            row["base_yaw"] = 0.1 * frame
            row["gait_name"] = "trot"
            for index in range(12):
                row[f"q{index}"] = float(index) + frame * 0.01
                row[f"dq{index}"] = float(index) * 0.1
                row[f"q_actual{index}"] = 100.0 + float(index) + frame * 0.01
                row[f"dq_actual{index}"] = 200.0 + float(index) * 0.1
                row[f"tau{index}"] = float(index) * 0.2
            writer.writerow(row)


def _write_transition_csv(path: Path, frame_count: int = 100) -> None:
    fields = [
        "time", "base_px", "base_py", "base_pz", "base_yaw", "base_pitch", "base_roll",
        "base_actual_px", "base_actual_py", "base_actual_pz",
        "base_actual_yaw", "base_actual_pitch", "base_actual_roll", "actual_state_valid",
        "root_lin_vel_bx", "root_lin_vel_by", "root_lin_vel_bz",
        "root_ang_vel_bx", "root_ang_vel_by", "root_ang_vel_bz",
        *[f"q{i}" for i in range(12)], *[f"dq{i}" for i in range(12)],
        *[f"q_actual{i}" for i in range(12)], *[f"dq_actual{i}" for i in range(12)],
        *[f"contact{i}" for i in range(4)], "cmd_vx", "cmd_vy", "cmd_wz",
        *[f"tau{i}" for i in range(12)], "gait_name",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for frame in range(frame_count):
            if frame < 30:
                command_x = 0.30
            elif frame < 70:
                command_x = 0.30 - 0.60 * (frame - 29) / 40.0
            else:
                command_x = -0.30
            row = {field: 0.0 for field in fields}
            row["time"] = frame * 0.02
            row["base_pz"] = 0.3
            row["base_actual_pz"] = 0.4
            row["actual_state_valid"] = 1.0
            row["cmd_vx"] = command_x
            row["gait_name"] = "trot"
            for index in range(12):
                row[f"q{index}"] = float(index)
                row[f"dq{index}"] = 0.1
                row[f"q_actual{index}"] = 100.0 + float(index)
                row[f"dq_actual{index}"] = 20.0
                row[f"tau{index}"] = 0.2
            writer.writerow(row)


class MpcCsvConverterTest(unittest.TestCase):
    def test_converter_emits_amp_state_transition_and_replay_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "forward_slow.csv"
            output = Path(directory) / "forward_slow.npz"
            _write_csv(source)
            data = load_mpc_csv(source)
            foot_pos = np.ones((4, 4, 3), dtype=np.float32)
            foot_vel = np.zeros((4, 4, 3), dtype=np.float32)
            arrays = build_motion_arrays(data, foot_pos, foot_vel)
            save_motion_npz(output, arrays, name="forward_slow", style="forward_slow", source=source)
            with np.load(output) as loaded:
                saved = {key: loaded[key].copy() for key in loaded.files}
            metadata = json.loads(output.with_suffix(output.suffix + ".json").read_text(encoding="utf-8"))

        self.assertEqual(saved["amp_state"].shape, (4, AMP_STATE_DIM))
        self.assertEqual(saved["amp_transition"].shape, (3, AMP_TRANSITION_DIM))
        self.assertEqual(saved["joint_pos"].shape, (4, 12))
        self.assertAlmostEqual(float(saved["joint_pos"][0, 0]), 100.0)
        self.assertAlmostEqual(float(saved["joint_pos_ref"][0, 0]), 0.0)
        self.assertAlmostEqual(float(saved["base_height"][0]), 0.4)
        self.assertAlmostEqual(float(saved["base_height_ref"][0]), 0.3)
        self.assertEqual(metadata["amp_state_source"], "actual_robot_state")
        self.assertEqual(saved["joint_vel"].shape, (4, 12))
        self.assertEqual(saved["foot_pos_body"].shape, (4, 4, 3))
        self.assertEqual(saved["foot_vel_body"].shape, (4, 4, 3))
        self.assertEqual(saved["torque"].shape, (4, 12))
        self.assertTrue(np.allclose(np.linalg.norm(saved["root_quat_xyzw"], axis=1), 1.0, atol=1e-5))

    def test_amp_state_does_not_append_diagnostic_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "forward_slow.csv"
            _write_csv(source)
            arrays = load_mpc_csv(source)

        self.assertEqual(arrays["amp_state"].shape[-1], AMP_STATE_DIM)
        self.assertEqual(arrays["amp_transition"].shape[-1], AMP_TRANSITION_DIM)
        self.assertEqual(arrays["command_b"].shape[-1], 3)
        self.assertEqual(arrays["torque"].shape[-1], 12)

    def test_preserve_transitions_keeps_cross_command_motion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            output = root / "output"
            source.mkdir()
            _write_transition_csv(source / "transition_forward_to_backward_0000.csv")

            completed = subprocess.run(
                [
                sys.executable, "training/convert_mpc_csv_amp_dataset.py",
                "--source", str(source), "--output", str(output),
                "--min_frames", "20", "--preserve-transitions",
                ],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=False,
                )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["num_sequences"], 1)
            self.assertEqual(len(manifest["motions"]), 1)
            motion = manifest["motions"][0]
            self.assertEqual(motion["style"], "backward")
            self.assertEqual(motion["transition_from"], "forward")
            self.assertEqual(motion["transition_to"], "backward")
            self.assertEqual(motion["frames"], 100)
            with np.load(output / motion["output"], allow_pickle=False) as loaded:
                self.assertEqual(loaded["amp_state"].shape[0], 100)
                self.assertEqual(loaded["amp_transition"].shape[0], 99)
                self.assertAlmostEqual(float(loaded["command_b"][0, 0]), 0.30)
                self.assertAlmostEqual(float(loaded["command_b"][-1, 0]), -0.30)


if __name__ == "__main__":
    unittest.main()
