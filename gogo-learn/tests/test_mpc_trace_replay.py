from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


class MPCTraceReplayTest(unittest.TestCase):
    def test_loads_trace_and_reconstructs_root_motion(self) -> None:
        from gogo_learn.dreamwaq.mpc_trace import build_replay_states, load_mpc_trace

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forward_slow.jsonl"
            payload = {
                "metadata": {
                    "schema": "gogo_a1_mpc_amp_expert/v1",
                    "name": "forward_slow",
                    "joint_order": [
                        "FL_hip_joint",
                        "FL_thigh_joint",
                        "FL_calf_joint",
                        "FR_hip_joint",
                        "FR_thigh_joint",
                        "FR_calf_joint",
                        "RL_hip_joint",
                        "RL_thigh_joint",
                        "RL_calf_joint",
                        "RR_hip_joint",
                        "RR_thigh_joint",
                        "RR_calf_joint",
                    ],
                }
            }
            samples = [
                {
                    "t": 0.0,
                    "base_lin_vel_b": [1.0, 0.0, 0.0],
                    "base_ang_vel_b": [0.0, 0.0, 0.0],
                    "base_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "base_height": 0.25,
                    "joint_pos": [0.0] * 12,
                    "joint_vel": [0.0] * 12,
                    "foot_pos_body": [[0.0, 0.0, 0.0]] * 4,
                    "foot_contact": [False, False, False, False],
                    "safe": True,
                },
                {
                    "t": 0.02,
                    "base_lin_vel_b": [1.0, 0.0, 0.0],
                    "base_ang_vel_b": [0.0, 0.0, 0.0],
                    "base_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "base_height": 0.25,
                    "joint_pos": [0.1] * 12,
                    "joint_vel": [0.0] * 12,
                    "foot_pos_body": [[0.0, 0.0, 0.0]] * 4,
                    "foot_contact": [False, False, False, False],
                    "safe": True,
                },
            ]
            path.write_text(
                "\n".join([json.dumps(payload), *(json.dumps(sample) for sample in samples)]),
                encoding="utf-8",
            )

            trace = load_mpc_trace(path)
            replay = build_replay_states(trace)

        self.assertEqual(trace.metadata["name"], "forward_slow")
        self.assertEqual(trace.frame_count, 2)
        self.assertEqual(tuple(trace.joint_order), tuple(payload["metadata"]["joint_order"]))
        np.testing.assert_allclose(replay.root_pose_w[:, :3], np.array([[0.0, 0.0, 0.25], [0.02, 0.0, 0.25]]))
        np.testing.assert_allclose(replay.root_pose_w[:, 3:7], np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]))
        np.testing.assert_allclose(replay.root_velocity_w[0, :3], np.array([1.0, 0.0, 0.0]))

    def test_rotated_body_velocity_is_reconstructed_in_world_frame(self) -> None:
        from gogo_learn.dreamwaq.mpc_trace import build_replay_states, load_mpc_trace

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "turn_left.jsonl"
            payload = {
                "metadata": {
                    "schema": "gogo_a1_mpc_amp_expert/v1",
                    "name": "turn_left",
                    "joint_order": [
                        "FL_hip_joint",
                        "FL_thigh_joint",
                        "FL_calf_joint",
                        "FR_hip_joint",
                        "FR_thigh_joint",
                        "FR_calf_joint",
                        "RL_hip_joint",
                        "RL_thigh_joint",
                        "RL_calf_joint",
                        "RR_hip_joint",
                        "RR_thigh_joint",
                        "RR_calf_joint",
                    ],
                }
            }
            yaw_90 = np.sqrt(0.5)
            samples = [
                {
                    "t": 0.0,
                    "base_lin_vel_b": [1.0, 0.0, 0.0],
                    "base_ang_vel_b": [0.0, 0.0, 0.0],
                    "base_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "base_pos_w": [1.0, 2.0, 0.25],
                    "base_height": 0.25,
                    "joint_pos": [0.0] * 12,
                    "joint_vel": [0.0] * 12,
                    "foot_pos_body": [[0.0, 0.0, 0.0]] * 4,
                    "foot_contact": [False, False, False, False],
                    "safe": True,
                },
                {
                    "t": 0.02,
                    "base_lin_vel_b": [1.0, 0.0, 0.0],
                    "base_ang_vel_b": [0.0, 0.0, 0.0],
                    "base_quat_xyzw": [0.0, 0.0, yaw_90, yaw_90],
                    "base_pos_w": [1.0, 2.0, 0.25],
                    "base_height": 0.25,
                    "joint_pos": [0.0] * 12,
                    "joint_vel": [0.0] * 12,
                    "foot_pos_body": [[0.0, 0.0, 0.0]] * 4,
                    "foot_contact": [False, False, False, False],
                    "safe": True,
                },
            ]
            path.write_text(
                "\n".join([json.dumps(payload), *(json.dumps(sample) for sample in samples)]),
                encoding="utf-8",
            )

            trace = load_mpc_trace(path)
            replay = build_replay_states(trace)

        np.testing.assert_allclose(replay.root_pose_w[:, :3], np.array([[1.0, 2.0, 0.25], [1.0, 2.0, 0.25]]))
        np.testing.assert_allclose(replay.root_velocity_w[1, :3], np.array([0.0, 1.0, 0.0]), atol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
