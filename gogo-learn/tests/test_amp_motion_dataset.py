from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gogo_learn.dreamwaq.amp_motion import (
    AMP_JOINT_ORDER,
    SOURCE_DEFAULT_JOINT_POS,
    TARGET_DEFAULT_JOINT_POS,
    convert_legacy_motion,
    load_legacy_motion,
    retarget_joint_positions,
)


def _write_motion(path: Path, *, frame_count: int = 6, frame_duration: float = 0.02) -> None:
    frames = []
    for index in range(frame_count):
        frame = np.zeros(61, dtype=np.float64)
        frame[0] = index * 0.02
        frame[3:7] = (0.0, 0.0, 0.0, 1.0)
        # Legacy block order is FR, FL, RR, RL.
        frame[7:19] = np.arange(12, dtype=np.float64) + index * 0.1
        frame[31] = 1.15
        frame[37:49] = 2.0
        frames.append(frame.tolist())
    path.write_text(
        json.dumps(
            {
                "LoopMode": "Wrap",
                "FrameDuration": frame_duration,
                "MotionWeight": 1.0,
                "Frames": frames,
            }
        ),
        encoding="utf-8",
    )


class AMPMotionDatasetTest(unittest.TestCase):
    def test_excluded_styles_are_not_sampled(self) -> None:
        from gogo_learn.dreamwaq.amp_style import AMPExpertDataset, STYLE_TO_ID

        dataset = AMPExpertDataset(
            Path(__file__).resolve().parents[1] / "data/amp/a1_pace_mpc_v1/manifest.json",
            device="cpu",
            excluded_styles={"stand"},
        )
        self.assertNotIn(STYLE_TO_ID["stand"], dataset.transitions)

    def test_legacy_loader_reorders_leg_blocks_to_amp_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pace.npy.txt"
            _write_motion(path)
            motion = load_legacy_motion(path, style="pace")

        self.assertEqual(motion.joint_names, AMP_JOINT_ORDER)
        np.testing.assert_allclose(
            motion.joint_pos[0],
            np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.float64),
        )
        self.assertEqual(motion.fps, 50.0)

    def test_retarget_preserves_deviation_about_current_nominal_pose(self) -> None:
        q = SOURCE_DEFAULT_JOINT_POS[None, :] + 0.05
        result = retarget_joint_positions(q, SOURCE_DEFAULT_JOINT_POS, TARGET_DEFAULT_JOINT_POS)

        np.testing.assert_allclose(result, TARGET_DEFAULT_JOINT_POS[None, :] + 0.05)

    def test_conversion_resamples_to_50_hz_and_recomputes_joint_velocity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pace.txt"
            _write_motion(path, frame_count=8, frame_duration=0.021)
            converted = convert_legacy_motion(path, style="pace", target_fps=50.0)

        self.assertEqual(converted.fps, 50.0)
        self.assertEqual(converted.joint_pos.shape[1], 12)
        self.assertEqual(converted.joint_vel.shape, converted.joint_pos.shape)
        self.assertTrue(np.isfinite(converted.joint_pos).all())
        self.assertTrue(np.isfinite(converted.joint_vel).all())
        self.assertTrue(np.isfinite(converted.base_lin_vel).all())

    def test_trot_time_scaling_limits_reference_speed_to_one_meter_per_second(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trot.txt"
            _write_motion(path, frame_count=20, frame_duration=0.021)
            converted = convert_legacy_motion(
                path,
                style="trot",
                target_fps=50.0,
                target_planar_speed=1.0,
            )

        mean_speed = np.linalg.norm(converted.base_lin_vel[:, :2], axis=1).mean()
        self.assertAlmostEqual(mean_speed, 1.0, places=6)
        self.assertGreater(converted.duration_s, 20 * 0.021)

    def test_invalid_motion_shape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.txt"
            path.write_text(
                json.dumps({"FrameDuration": 0.02, "MotionWeight": 1.0, "Frames": [[0.0] * 60]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "61 columns"):
                load_legacy_motion(path, style="pace")


if __name__ == "__main__":
    unittest.main()
