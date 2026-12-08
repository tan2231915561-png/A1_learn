from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gogo_learn.dreamwaq.mpc_amp_replay import (
    frame_index,
    load_replay_motion,
)


class MpcAmpReplayContractTest(unittest.TestCase):
    def test_visual_replay_disables_robot_actuation_and_gravity(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "training/play_a1_mpc_amp_dataset.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("robot_cfg.actuators = {}", source)
        self.assertIn("robot_cfg.spawn.rigid_props.disable_gravity = True", source)
        self.assertNotIn("robot.write_data_to_sim()", source)
        self.assertNotIn("kinematic_enabled = True", source)
        self.assertIn("substeps", source)
        self.assertIn("quat_slerp", source)

    def test_replay_loader_preserves_recorded_state_and_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arrays = {
                "amp_state": np.zeros((4, 31), dtype=np.float32),
                "amp_transition": np.zeros((3, 62), dtype=np.float32),
                "time_s": np.arange(4, dtype=np.float32) * 0.02,
                "joint_pos": np.zeros((4, 12), dtype=np.float32),
                "joint_vel": np.zeros((4, 12), dtype=np.float32),
                "root_pos": np.zeros((4, 3), dtype=np.float32),
                "root_quat_xyzw": np.tile(np.array([[0, 0, 0, 1]], dtype=np.float32), (4, 1)),
                "base_lin_vel": np.zeros((4, 3), dtype=np.float32),
                "base_ang_vel": np.zeros((4, 3), dtype=np.float32),
                "base_height": np.full(4, 0.3, dtype=np.float32),
                "foot_pos_body": np.zeros((4, 4, 3), dtype=np.float32),
                "foot_vel_body": np.zeros((4, 4, 3), dtype=np.float32),
                "foot_contact": np.ones((4, 4), dtype=bool),
                "command_b": np.zeros((4, 3), dtype=np.float32),
                "torque": np.zeros((4, 12), dtype=np.float32),
                "gait_name": np.asarray(["stance"] * 4),
            }
            np.savez_compressed(root / "motion_0000_000.npz", schema="gogo_a1_pace_amp_motion/v3", **arrays)
            (root / "manifest.json").write_text(
                json.dumps({
                    "schema": "gogo_a1_pace_amp/v3",
                    "fps": 50.0,
                    "amp_state_dim": 31,
                    "amp_transition_dim": 62,
                    "styles": {"stand": ["motion_0000_000.npz"]},
                    "motions": [{"name": "motion_0000_000", "style": "stand", "output": "motion_0000_000.npz"}],
                }),
                encoding="utf-8",
            )

            motion = load_replay_motion(root / "manifest.json", sequence="motion_0000_000")

        self.assertEqual(motion.amp_state.shape, (4, 31))
        self.assertEqual(motion.amp_transition.shape, (3, 62))
        self.assertEqual(motion.joint_pos.shape, motion.joint_vel.shape)
        self.assertEqual(motion.root_pos.shape, (4, 3))
        self.assertEqual(motion.root_quat_xyzw.shape, (4, 4))
        self.assertEqual(motion.foot_pos_body.shape, (4, 4, 3))
        self.assertEqual(motion.torque.shape, (4, 12))

    def test_replay_loader_defaults_optional_visualization_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arrays = {
                "amp_state": np.zeros((4, 31), dtype=np.float32),
                "amp_transition": np.zeros((3, 62), dtype=np.float32),
                "time_s": np.arange(4, dtype=np.float32) * 0.02,
                "joint_pos": np.zeros((4, 12), dtype=np.float32),
                "joint_vel": np.zeros((4, 12), dtype=np.float32),
                "root_pos": np.zeros((4, 3), dtype=np.float32),
                "root_quat_xyzw": np.tile(np.array([[0, 0, 0, 1]], dtype=np.float32), (4, 1)),
                "base_lin_vel": np.zeros((4, 3), dtype=np.float32),
                "base_ang_vel": np.zeros((4, 3), dtype=np.float32),
                "base_height": np.full(4, 0.3, dtype=np.float32),
                "foot_pos_body": np.zeros((4, 4, 3), dtype=np.float32),
                "foot_vel_body": np.zeros((4, 4, 3), dtype=np.float32),
                "foot_contact": np.ones((4, 4), dtype=bool),
                "command_b": np.zeros((4, 3), dtype=np.float32),
            }
            np.savez_compressed(root / "motion_0000_000.npz", schema="gogo_a1_pace_amp_motion/v3", **arrays)
            (root / "manifest.json").write_text(
                json.dumps({
                    "schema": "gogo_a1_pace_amp/v3",
                    "fps": 50.0,
                    "amp_state_dim": 31,
                    "amp_transition_dim": 62,
                    "styles": {"forward_fast": ["motion_0000_000.npz"]},
                    "motions": [{"name": "motion_0000_000", "style": "forward_fast", "output": "motion_0000_000.npz"}],
                }),
                encoding="utf-8",
            )

            motion = load_replay_motion(root / "manifest.json", sequence="motion_0000_000")

        self.assertEqual(motion.torque.shape, (4, 12))
        self.assertTrue(np.allclose(motion.torque, 0.0))
        self.assertEqual(motion.gait_name.tolist(), ["converted"] * 4)

    def test_frame_index_wraps_or_clamps_recorded_frames(self) -> None:
        self.assertEqual(frame_index(51, 50, speed=1.0, loop=True), 1)
        self.assertEqual(frame_index(51, 50, speed=1.0, loop=False), 49)
        self.assertEqual(frame_index(3, 50, speed=2.0, loop=True), 6)


if __name__ == "__main__":
    unittest.main()
