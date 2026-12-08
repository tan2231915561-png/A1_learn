from __future__ import annotations

import unittest

from gogo_learn import MotionCommand, OpenLoopPositionController, load_a1_interface


class PositionControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.interface = load_a1_interface()
        self.controller = OpenLoopPositionController(self.interface, rate_limit_rad_per_s=None)

    def test_stand_command_returns_nominal_joint_targets(self) -> None:
        targets = self.controller.joint_targets_at_phase(0.35, MotionCommand())

        self.assertEqual(targets, self.interface.nominal_positions)

    def test_targets_follow_interface_order_and_limits(self) -> None:
        command = MotionCommand(vx=0.18, vy=0.14, yaw_rate=1.20)

        targets = self.controller.joint_targets_at_phase(0.23, command)

        self.assertEqual(len(targets), len(self.interface.joints))
        self.assertEqual(self.controller.joint_names, self.interface.joint_names)
        for target, joint in zip(targets, self.interface.joints):
            self.assertGreaterEqual(target, joint.limit_lower)
            self.assertLessEqual(target, joint.limit_upper)

    def test_forward_and_backward_commands_reverse_foot_x_stride(self) -> None:
        forward = self.controller.leg_states_at_phase(0.10, MotionCommand(vx=0.12))
        backward = self.controller.leg_states_at_phase(0.10, MotionCommand(vx=-0.12))
        nominal_by_leg = {
            state.leg: state
            for state in self.controller.leg_states_at_phase(0.10, MotionCommand())
        }

        for fwd_state, back_state in zip(forward, backward):
            self.assertEqual(fwd_state.leg, back_state.leg)
            nominal = nominal_by_leg[fwd_state.leg]
            fwd_dx = fwd_state.foot_position_hip[0] - nominal.foot_position_hip[0]
            back_dx = back_state.foot_position_hip[0] - nominal.foot_position_hip[0]
            self.assertAlmostEqual(fwd_dx, -back_dx, places=6)

    def test_left_and_right_commands_reverse_foot_y_stride(self) -> None:
        left = self.controller.leg_states_at_phase(0.10, MotionCommand(vy=0.10))
        right = self.controller.leg_states_at_phase(0.10, MotionCommand(vy=-0.10))
        nominal_by_leg = {
            state.leg: state
            for state in self.controller.leg_states_at_phase(0.10, MotionCommand())
        }

        for left_state, right_state in zip(left, right):
            nominal = nominal_by_leg[left_state.leg]
            left_dy = left_state.foot_position_hip[1] - nominal.foot_position_hip[1]
            right_dy = right_state.foot_position_hip[1] - nominal.foot_position_hip[1]
            self.assertAlmostEqual(left_dy, -right_dy, places=6)

    def test_yaw_left_and_right_commands_reverse_foot_y_stride(self) -> None:
        yaw_left = {
            state.leg: state
            for state in self.controller.leg_states_at_phase(0.10, MotionCommand(yaw_rate=0.70))
        }
        yaw_right = {
            state.leg: state
            for state in self.controller.leg_states_at_phase(0.10, MotionCommand(yaw_rate=-0.70))
        }
        nominal_by_leg = {
            state.leg: state
            for state in self.controller.leg_states_at_phase(0.10, MotionCommand())
        }

        for leg, left_state in yaw_left.items():
            left_dy = left_state.foot_position_hip[1] - nominal_by_leg[leg].foot_position_hip[1]
            right_dy = yaw_right[leg].foot_position_hip[1] - nominal_by_leg[leg].foot_position_hip[1]
            self.assertAlmostEqual(left_dy, -right_dy, places=6)

    def test_yaw_command_front_and_rear_stride_intentions_are_opposite(self) -> None:
        command = MotionCommand(yaw_rate=0.70)
        frequency = self.controller.gait_frequency(command)

        front_stride_y = self.controller._stride_for_leg("FL", command, frequency)[1]
        rear_stride_y = self.controller._stride_for_leg("RL", command, frequency)[1]

        self.assertLess(front_stride_y, 0.0)
        self.assertGreater(rear_stride_y, 0.0)

    def test_rate_limiter_bounds_step_to_step_target_change(self) -> None:
        controller = OpenLoopPositionController(self.interface, rate_limit_rad_per_s=1.0)
        controller.reset()

        first = controller.advance(0.02, MotionCommand(vx=0.18))

        for nominal, target in zip(self.interface.nominal_positions, first):
            self.assertLessEqual(abs(target - nominal), 0.0200001)


if __name__ == "__main__":
    unittest.main()
