from __future__ import annotations

import unittest
from pathlib import Path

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
    def test_go2_tracking_profile_changes_only_velocity_tracking(self) -> None:
        previous = get_reward_profile("terrain_stumble025_tracking120")
        profile = get_reward_profile("terrain_go2_tracking_no_hip")
        self.assertEqual(profile["track_lin_vel_xy_exp"], {"weight": 1.0, "std": 0.5, "std_y": 0.5})
        self.assertEqual(profile["track_ang_vel_z_exp"], {"weight": 0.5, "std": 0.5})
        for name, term in previous.items():
            if name not in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp"):
                self.assertEqual(profile[name], term, name)

    def test_flat_stability_profile_preserves_lateral_commands_and_strengthens_pose_terms(self) -> None:
        profile = get_reward_profile("flat_stability")

        self.assertEqual(profile["track_lin_vel_xy_exp"], {"weight": 1.0, "std": 0.25})
        self.assertEqual(profile["track_ang_vel_z_exp"], {"weight": 0.5, "std": 0.25})
        self.assertEqual(profile["base_height_l2"]["weight"], -5.0)
        self.assertEqual(profile["flat_orientation_l2"]["weight"], -0.8)
        self.assertEqual(profile["ang_vel_xy_l2"]["weight"], -0.10)
        self.assertEqual(profile["lateral_vel_penalty"]["weight"], -0.25)
        self.assertEqual(profile["dreamwaq_foot_clearance"]["weight"], -0.5)

    def test_flat_stability_strong_profile_increases_pose_and_lateral_residual_penalties(self) -> None:
        profile = get_reward_profile("flat_stability_strong")

        self.assertEqual(profile["track_lin_vel_xy_exp"], {"weight": 1.0, "std": 0.25})
        self.assertEqual(profile["flat_orientation_l2"]["weight"], -1.2)
        self.assertEqual(profile["ang_vel_xy_l2"]["weight"], -0.15)
        self.assertEqual(profile["lateral_vel_penalty"]["weight"], -0.5)
        self.assertEqual(profile["base_height_l2"]["weight"], -5.0)

    def test_flat_stability_stronger_profile_increases_pose_lateral_and_clearance_penalties(self) -> None:
        profile = get_reward_profile("flat_stability_stronger")

        self.assertEqual(profile["flat_orientation_l2"]["weight"], -1.8)
        self.assertEqual(profile["ang_vel_xy_l2"]["weight"], -0.25)
        self.assertEqual(profile["lateral_vel_penalty"]["weight"], -0.75)
        self.assertEqual(profile["dreamwaq_foot_clearance"]["weight"], -0.75)

    def test_flat_stability_stronger_profile_has_low_speed_yaw_hold_term(self) -> None:
        profile = get_reward_profile("flat_stability_stronger")
        self.assertEqual(profile["yaw_hold_low_speed_l2"]["weight"], -0.25)

        mdp_source = (Path(__file__).parents[1] / "isaaclab_ext" / "a1_locomotion" / "mdp.py").read_text(encoding="utf-8")
        env_cfg_source = (
            Path(__file__).parents[1] / "isaaclab_ext" / "a1_locomotion" / "pace_dreamwaq_amp_env_cfg.py"
        ).read_text(encoding="utf-8")
        self.assertIn("def yaw_hold_low_speed_l2", mdp_source)
        self.assertIn("root_ang_vel_b[:, 2]", mdp_source)
        self.assertIn("yaw_hold_low_speed_l2", env_cfg_source)

    def test_yaw_hold_profile_penalizes_zero_command_drift_at_all_speeds(self) -> None:
        profile = get_reward_profile("flat_stability_yaw_hold")
        self.assertEqual(profile["yaw_hold_no_command_l2"]["weight"], -2.0)
        mdp_source = (Path(__file__).parents[1] / "isaaclab_ext" / "a1_locomotion" / "mdp.py").read_text(encoding="utf-8")
        env_cfg_source = (
            Path(__file__).parents[1] / "isaaclab_ext" / "a1_locomotion" / "pace_dreamwaq_amp_env_cfg.py"
        ).read_text(encoding="utf-8")
        self.assertIn("def yaw_hold_no_command_l2", mdp_source)
        self.assertIn("yaw_hold_no_command_l2", env_cfg_source)

    def test_terrain_go2_adaptive_profile_relaxes_stair_hostile_terms(self) -> None:
        profile = get_reward_profile("terrain_go2_adaptive_24000")
        self.assertEqual(profile["flat_orientation_l2"]["weight"], -0.5)
        self.assertEqual(profile["ang_vel_xy_l2"]["weight"], -0.10)
        self.assertEqual(profile["lateral_vel_penalty"]["weight"], 0.0)
        self.assertEqual(profile["paper_non_foot_collision"]["weight"], -0.25)
        self.assertEqual(profile["base_height_l2"]["weight"], -5.0)
        self.assertEqual(profile["dreamwaq_foot_clearance"]["weight"], -0.75)

    def test_go2_calibration_uses_reference_l1_height_weight_and_disables_clearance(self) -> None:
        profile = get_reward_profile("flat_go2_calibrated_no_clearance")
        self.assertEqual(profile["track_lin_vel_xy_exp"], {"weight": 1.0, "std": 0.25})
        self.assertEqual(profile["track_ang_vel_z_exp"], {"weight": 0.5, "std": 0.25})
        self.assertEqual(profile["base_height_l2"]["weight"], -5.0)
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
