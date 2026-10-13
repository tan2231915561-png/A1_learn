from __future__ import annotations

import unittest

from gogo_learn.dreamwaq.amp_reward_config import (
    apply_reward_profile,
    get_reward_profile,
)


class _Term:
    def __init__(self, weight: float = 0.0) -> None:
        self.weight = weight
        self.params = {}


class _Rewards:
    def __init__(self) -> None:
        for name in (
            "track_lin_vel_xy_exp",
            "track_ang_vel_z_exp",
            "lin_vel_z_l2",
            "dof_torques_l2",
            "ang_vel_xy_l2",
            "flat_orientation_l2",
            "action_rate_l2",
            "dof_acc_l2",
            "dof_pos_limits",
            "base_height_l2",
            "joint_power",
            "action_smoothness",
            "power_distribution",
            "lateral_vel_penalty",
            "dreamwaq_foot_clearance",
            "paper_non_foot_collision",
            "stumble",
            "rear_hip_limit",
        ):
            setattr(self, name, _Term())
        self.hip_joint_deviation = None


class _Cfg:
    def __init__(self) -> None:
        self.rewards = _Rewards()


class AmpRewardProfileTest(unittest.TestCase):
    def test_go2_calibration_retains_squared_a1_height_and_disables_clearance(self) -> None:
        profile = get_reward_profile("flat_go2_calibrated_no_clearance")
        self.assertEqual(profile["track_lin_vel_xy_exp"], {"weight": 1.0, "std": 0.5})
        self.assertEqual(profile["track_ang_vel_z_exp"], {"weight": 0.5, "std": 0.5})
        self.assertAlmostEqual(profile["base_height_l2"]["weight"] * 0.05**2, -5.0 * 0.05)
        self.assertEqual(profile["flat_orientation_l2"]["weight"], -0.2)
        self.assertEqual(profile["ang_vel_xy_l2"]["weight"], -0.05)
        self.assertEqual(profile["dreamwaq_foot_clearance"]["weight"], 0.0)
        self.assertEqual(profile["lateral_vel_penalty"]["weight"], 0.0)

    def test_full_task_profile_enables_all_instantiated_flat_terms(self) -> None:
        profile = get_reward_profile("flat_full_task")

        self.assertEqual(profile["track_lin_vel_xy_exp"]["weight"], 1.5)
        self.assertEqual(profile["track_lin_vel_xy_exp"]["std"], 0.5)
        self.assertEqual(profile["track_ang_vel_z_exp"]["weight"], 0.75)
        self.assertEqual(profile["track_ang_vel_z_exp"]["std"], 0.5)
        self.assertEqual(profile["dof_pos_limits"]["weight"], -2.0)
        self.assertEqual(profile["joint_power"]["weight"], -2.0e-5)
        self.assertEqual(profile["base_height_l2"]["weight"], -1.0)
        self.assertEqual(profile["dof_torques_l2"]["weight"], -1.0e-4)
        self.assertEqual(profile["dreamwaq_foot_clearance"]["weight"], -0.5)
        self.assertEqual(profile["paper_non_foot_collision"]["weight"], -1.0)
        self.assertEqual(profile["stumble"]["weight"], -0.5)
        self.assertEqual(profile["rear_hip_limit"]["weight"], -1.0)

    def test_apply_profile_skips_uninstantiated_terms(self) -> None:
        cfg = _Cfg()

        apply_reward_profile(cfg, "flat_full_task")

        self.assertEqual(cfg.rewards.flat_orientation_l2.weight, -0.2)
        self.assertEqual(cfg.rewards.dreamwaq_foot_clearance.weight, -0.5)
        self.assertIsNone(cfg.rewards.hip_joint_deviation)

    def test_full_task_no_height_profile_keeps_other_terms_enabled(self) -> None:
        profile = get_reward_profile("flat_full_task_no_height")

        self.assertEqual(profile["base_height_l2"]["weight"], 0.0)
        self.assertEqual(profile["lin_vel_z_l2"]["weight"], -2.0)
        self.assertEqual(profile["flat_orientation_l2"]["weight"], -0.2)
        self.assertEqual(profile["dreamwaq_foot_clearance"]["weight"], -0.5)

    def test_full_task_no_clearance_keeps_base_height_enabled(self) -> None:
        profile = get_reward_profile("flat_full_task_no_clearance")

        self.assertEqual(profile["base_height_l2"]["weight"], -1.0)
        self.assertEqual(profile["dreamwaq_foot_clearance"]["weight"], 0.0)
        self.assertNotEqual(profile["track_lin_vel_xy_exp"]["weight"], 0.0)
        self.assertNotEqual(profile["track_ang_vel_z_exp"]["weight"], 0.0)

    def test_full_task_no_height_no_clearance_disables_only_requested_terms(self) -> None:
        profile = get_reward_profile("flat_full_task_no_height_no_clearance")

        self.assertEqual(profile["base_height_l2"]["weight"], 0.0)
        self.assertEqual(profile["dreamwaq_foot_clearance"]["weight"], 0.0)
        self.assertNotEqual(profile["track_lin_vel_xy_exp"]["weight"], 0.0)
        self.assertNotEqual(profile["track_ang_vel_z_exp"]["weight"], 0.0)
        self.assertNotEqual(profile["lin_vel_z_l2"]["weight"], 0.0)
        self.assertNotEqual(profile["flat_orientation_l2"]["weight"], 0.0)
        self.assertNotEqual(profile["action_rate_l2"]["weight"], 0.0)
        self.assertNotEqual(profile["dof_acc_l2"]["weight"], 0.0)
        self.assertNotEqual(profile["dof_pos_limits"]["weight"], 0.0)
        self.assertNotEqual(profile["joint_power"]["weight"], 0.0)
        self.assertNotEqual(profile["action_smoothness"]["weight"], 0.0)
        self.assertNotEqual(profile["power_distribution"]["weight"], 0.0)
        self.assertNotEqual(profile["paper_non_foot_collision"]["weight"], 0.0)
        self.assertNotEqual(profile["stumble"]["weight"], 0.0)
        self.assertNotEqual(profile["rear_hip_limit"]["weight"], 0.0)

    def test_no_height_lateral_profile_enables_only_lateral_residual(self) -> None:
        profile = get_reward_profile("flat_full_task_no_height_no_clearance_lateral")

        self.assertEqual(profile["base_height_l2"]["weight"], 0.0)
        self.assertEqual(profile["dreamwaq_foot_clearance"]["weight"], 0.0)
        self.assertEqual(profile["lateral_vel_penalty"]["weight"], -0.5)
        self.assertNotEqual(profile["lin_vel_z_l2"]["weight"], 0.0)

    def test_unknown_profile_fails_with_valid_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "flat_full_task"):
            get_reward_profile("not_a_profile")


if __name__ == "__main__":
    unittest.main()
