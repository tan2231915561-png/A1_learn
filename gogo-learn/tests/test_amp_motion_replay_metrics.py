from __future__ import annotations

import unittest

import numpy as np

from gogo_learn.dreamwaq.amp_motion import audit_foot_kinematics


class AMPMotionReplayMetricsTest(unittest.TestCase):
    def test_valid_stance_passes_width_crossing_and_ground_checks(self) -> None:
        feet = np.array(
            [
                [[0.2, 0.16, -0.30], [0.2, -0.16, -0.30], [-0.2, 0.16, -0.30], [-0.2, -0.16, -0.30]],
                [[0.2, 0.15, -0.30], [0.2, -0.15, -0.30], [-0.2, 0.15, -0.30], [-0.2, -0.15, -0.30]],
            ]
        )
        result = audit_foot_kinematics(
            feet,
            root_height=np.array([0.30, 0.30]),
            reference_front_width=0.32,
            reference_rear_width=0.32,
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["cross_fraction"], 0.0)
        self.assertEqual(result["below_ground_fraction"], 0.0)

    def test_crossed_or_penetrating_feet_fail_the_hard_gate(self) -> None:
        feet = np.array(
            [[[0.2, -0.01, -0.35], [0.2, 0.01, -0.35], [-0.2, 0.03, -0.35], [-0.2, -0.03, -0.35]]]
        )
        result = audit_foot_kinematics(
            feet,
            root_height=np.array([0.30]),
            reference_front_width=0.32,
            reference_rear_width=0.32,
        )

        self.assertFalse(result["passed"])
        self.assertGreater(result["cross_fraction"], 0.0)
        self.assertGreater(result["below_ground_fraction"], 0.0)


if __name__ == "__main__":
    unittest.main()
