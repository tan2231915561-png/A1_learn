from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gogo_learn.dreamwaq.mpc_amp_merge import merge_mpc_amp_datasets


def _write_source(root: Path, prefix: str, style: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    frames = 3
    state = np.arange(frames * 31, dtype=np.float32).reshape(frames, 31)
    arrays = {
        "amp_state": state,
        "amp_transition": np.concatenate((state[:-1], state[1:]), axis=1),
        "time_s": np.arange(frames, dtype=np.float32) * 0.02,
        "joint_pos": np.zeros((frames, 12), dtype=np.float32),
        "joint_vel": np.zeros((frames, 12), dtype=np.float32),
        "joint_pos_ref": np.zeros((frames, 12), dtype=np.float32),
        "joint_vel_ref": np.zeros((frames, 12), dtype=np.float32),
        "root_pos": np.zeros((frames, 3), dtype=np.float32),
        "root_pos_ref": np.zeros((frames, 3), dtype=np.float32),
        "root_rpy": np.zeros((frames, 3), dtype=np.float32),
        "root_rpy_ref": np.zeros((frames, 3), dtype=np.float32),
        "root_quat_xyzw": np.tile(np.array([[0, 0, 0, 1]], dtype=np.float32), (frames, 1)),
        "root_quat_xyzw_ref": np.tile(np.array([[0, 0, 0, 1]], dtype=np.float32), (frames, 1)),
        "base_lin_vel": np.zeros((frames, 3), dtype=np.float32),
        "base_ang_vel": np.zeros((frames, 3), dtype=np.float32),
        "base_height": np.full(frames, 0.3, dtype=np.float32),
        "base_height_ref": np.full(frames, 0.3, dtype=np.float32),
        "foot_pos_body": np.zeros((frames, 4, 3), dtype=np.float32),
        "foot_vel_body": np.zeros((frames, 4, 3), dtype=np.float32),
        "foot_contact": np.ones((frames, 4), dtype=bool),
        "command_b": np.zeros((frames, 3), dtype=np.float32),
        "torque": np.zeros((frames, 12), dtype=np.float32),
        "gait_name": np.asarray(["trot"] * frames),
    }
    output = root / f"{prefix}.npz"
    np.savez_compressed(output, schema="gogo_a1_pace_amp_motion/v3", **arrays)
    manifest = {
        "schema": "gogo_a1_pace_amp/v3",
        "fps": 50.0,
        "amp_state_dim": 31,
        "amp_transition_dim": 62,
        "amp_state_source": "actual_robot_state",
        "joint_order": [
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
            "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        ],
        "foot_order": ["FL", "FR", "RL", "RR"],
        "styles": {style: [output.name]},
        "required_styles": [style],
        "motions": [{
            "name": prefix,
            "style": style,
            "output": output.name,
            "frames": frames,
        }],
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


class MpcAmpDatasetMergeTest(unittest.TestCase):
    def test_merge_rewrites_unique_sequences_and_preserves_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = _write_source(root / "first", "motion", "forward_slow")
            second = _write_source(root / "second", "motion", "forward_fast")
            output = root / "merged"

            manifest_path = merge_mpc_amp_datasets([first, second], output, require_complete=False)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            with np.load(output / "isaaclab_motions.npz") as loaded:
                aggregate = {key: loaded[key].copy() for key in loaded.files}

        self.assertEqual(manifest["amp_state_source"], "actual_robot_state")
        self.assertEqual(manifest["num_sequences"], 2)
        self.assertEqual(manifest["styles"]["forward_slow"], ["first__motion.npz"])
        self.assertEqual(manifest["styles"]["forward_fast"], ["second__motion.npz"])
        self.assertEqual(manifest["motions"][0]["name"], "first__motion")
        self.assertEqual(manifest["motions"][1]["name"], "second__motion")
        np.testing.assert_array_equal(aggregate["sequence_lengths"], np.array([3, 3], dtype=np.int32))
        self.assertTrue(np.all(np.diff(aggregate["time_s"]) > 0.0))
        self.assertEqual(aggregate["motions"].shape, (6, 31))

    def test_merge_rejects_reference_only_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = _write_source(Path(directory) / "source", "motion", "forward_slow")
            payload = json.loads(source.read_text(encoding="utf-8"))
            payload["amp_state_source"] = "mpc_reference"
            source.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "actual_robot_state"):
                merge_mpc_amp_datasets([source], Path(directory) / "merged")


if __name__ == "__main__":
    unittest.main()
