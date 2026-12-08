from __future__ import annotations

import unittest

from gogo_learn import load_a1_interface
from gogo_learn.mjcf import parse_bodies, parse_hinge_joints, parse_sites


class A1InterfaceTest(unittest.TestCase):
    def test_dog_interface_contract(self) -> None:
        interface = load_a1_interface()

        self.assertEqual(interface.name, "servo_dog")
        self.assertEqual(interface.asset_format, "mjcf")
        self.assertEqual(interface.base_link, "base")
        self.assertEqual(interface.imu_link, "imu")
        self.assertEqual(interface.action_size, 12)
        self.assertEqual(interface.student_observation_size, 47)
        self.assertEqual(
            interface.joint_names,
            (
                "fr_hip_abduction",
                "fr_hip_pitch",
                "fr_knee",
                "fl_hip_abduction",
                "fl_hip_pitch",
                "fl_knee",
                "rr_hip_abduction",
                "rr_hip_pitch",
                "rr_knee",
                "rl_hip_abduction",
                "rl_hip_pitch",
                "rl_knee",
            ),
        )
        self.assertEqual(
            interface.leg_phase_offsets,
            {
                "FR": 0.5,
                "FL": 0.0,
                "RR": 0.0,
                "RL": 0.5,
            },
        )
        self.assertEqual(
            interface.action_scales,
            (0.18, 0.30, 0.34, 0.18, 0.30, 0.34, 0.18, 0.30, 0.34, 0.18, 0.30, 0.34),
        )
        self.assertEqual(tuple(joint.effort_limit for joint in interface.joints), (0.686466,) * 12)
        self.assertEqual(tuple(joint.velocity_limit for joint in interface.joints), (7.0,) * 12)
        self.assertEqual(interface.gait_f_min_hz, 1.4)
        self.assertEqual(interface.gait_f_max_hz, 3.2)
        self.assertEqual(interface.gait_frequency_gain, 0.8)
        self.assertIn("norm([vx_cmd, vy_cmd])", interface.gait_frequency_formula)

    def test_unitree_a1_interface_contract_is_preserved(self) -> None:
        interface = load_a1_interface("configs/a1_interface_unitree.toml")

        self.assertEqual(interface.name, "unitree_a1")
        self.assertEqual(interface.asset_format, "urdf")
        self.assertEqual(interface.base_link, "trunk")
        self.assertEqual(interface.imu_link, "imu_link")
        self.assertEqual(
            interface.joint_names,
            (
                "FR_hip_joint",
                "FR_thigh_joint",
                "FR_calf_joint",
                "FL_hip_joint",
                "FL_thigh_joint",
                "FL_calf_joint",
                "RR_hip_joint",
                "RR_thigh_joint",
                "RR_calf_joint",
                "RL_hip_joint",
                "RL_thigh_joint",
                "RL_calf_joint",
            ),
        )
        self.assertEqual(
            interface.action_scales,
            (0.25, 0.45, 0.45, 0.25, 0.45, 0.45, 0.25, 0.45, 0.45, 0.25, 0.45, 0.45),
        )

    def test_action_postprocess_clamps_policy_outputs_and_joint_limits(self) -> None:
        interface = load_a1_interface()

        targets = interface.apply_action([2.0] * 12)
        expected = tuple(
            min(joint.nominal_position + joint.action_scale, joint.limit_upper)
            for joint in interface.joints
        )
        self.assertEqual(targets, expected)

    def test_dog_mjcf_matches_interface(self) -> None:
        interface = load_a1_interface()
        joints = parse_hinge_joints(interface.asset_path)
        bodies = parse_bodies(interface.asset_path)
        sites = parse_sites(interface.asset_path)

        expected_mjcf_order = (
            interface.joint_names[3:6]
            + interface.joint_names[0:3]
            + interface.joint_names[9:12]
            + interface.joint_names[6:9]
        )
        self.assertEqual(tuple(joint.name for joint in joints), expected_mjcf_order)
        self.assertIn(interface.base_link, bodies)
        self.assertIn(interface.imu_link, sites)
        self.assertTrue(set(interface.foot_links).issubset(set(bodies)))
        effort_by_name = {joint.name: joint.effort for joint in joints}
        for spec in interface.joints:
            self.assertEqual(effort_by_name[spec.name], spec.effort_limit)

        targets = interface.apply_action([-2.0] * 12)
        expected = tuple(
            max(joint.nominal_position - joint.action_scale, joint.limit_lower)
            for joint in interface.joints
        )
        self.assertEqual(targets, expected)


if __name__ == "__main__":
    unittest.main()
