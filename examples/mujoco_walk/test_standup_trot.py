#!/usr/bin/env python3
import unittest

import numpy as np

import mujoco_standup_trot as demo


class StandupTrotPlanTest(unittest.TestCase):
    def assertFeetClose(self, left, right, places=9):
        for leg in demo.walk.LEG_ORDER:
            np.testing.assert_allclose(left[leg], right[leg], atol=10 ** -places)

    def test_standup_interpolates_body_height_through_ik_feet(self):
        crouch = demo.standup_feet(0.0)
        stand = demo.standup_feet(1.0)

        for leg in demo.walk.LEG_ORDER:
            self.assertAlmostEqual(crouch[leg][2], -demo.CROUCH_HEIGHT_M)
            self.assertAlmostEqual(stand[leg][2], -demo.STAND_HEIGHT_M)
            self.assertAlmostEqual(crouch[leg][0], demo.walk.FOOT_X[leg])
            self.assertAlmostEqual(stand[leg][1], demo.walk.FOOT_Y[leg])

        q_stand = demo.q_from_feet(stand)
        self.assertEqual(q_stand.shape, (12,))

    def test_first_step_swings_fr_rl_in_place_with_fast_lift(self):
        stand = demo.standup_feet(1.0)
        start = demo.trot_step_feet(0.0, demo.DIAGONAL_FR_RL)
        quarter = demo.trot_step_feet(0.25, demo.DIAGONAL_FR_RL)
        mid = demo.trot_step_feet(0.5, demo.DIAGONAL_FR_RL)
        end = demo.trot_step_feet(1.0, demo.DIAGONAL_FR_RL)

        self.assertFeetClose(stand, start)

        for leg in demo.DIAGONAL_FR_RL:
            self.assertAlmostEqual(start[leg][2], -demo.STAND_HEIGHT_M)
            self.assertGreater(quarter[leg][2], -demo.STAND_HEIGHT_M + demo.SWING_HEIGHT_M * 0.65)
            self.assertGreater(mid[leg][2], -demo.STAND_HEIGHT_M + demo.SWING_HEIGHT_M * 0.95)
            self.assertAlmostEqual(end[leg][2], -demo.STAND_HEIGHT_M)
            self.assertAlmostEqual(start[leg][0], demo.walk.FOOT_X[leg])
            self.assertAlmostEqual(end[leg][0], demo.walk.FOOT_X[leg])

        for leg in demo.DIAGONAL_FL_RR:
            self.assertAlmostEqual(mid[leg][2], -demo.STAND_HEIGHT_M)
            self.assertAlmostEqual(start[leg][0], end[leg][0])

    def test_two_diagonal_steps_connect_without_foot_jump(self):
        first_end = demo.trot_step_feet(1.0, demo.DIAGONAL_FR_RL)
        second_start = demo.trot_step_feet(0.0, demo.DIAGONAL_FL_RR)

        self.assertFeetClose(first_end, second_start)

    def test_in_place_trot_uses_higher_frequency_for_five_seconds(self):
        self.assertAlmostEqual(demo.STEP_SEC, 0.25)
        self.assertAlmostEqual(demo.TROT_DURATION_SEC, 5.0)
        self.assertEqual(round(demo.TROT_DURATION_SEC / demo.STEP_SEC), 20)

        start_t = demo.STANDUP_SEC + demo.SETTLE_SEC
        quarter_phase = demo.feet_for_time(start_t + demo.STEP_SEC * 0.25)
        after_trot = demo.feet_for_time(start_t + demo.TROT_DURATION_SEC + 0.01)

        for leg in demo.DIAGONAL_FR_RL:
            self.assertGreater(quarter_phase[leg][2], -demo.STAND_HEIGHT_M + demo.SWING_HEIGHT_M * 0.65)
        self.assertFeetClose(after_trot, demo.nominal_feet(demo.STAND_HEIGHT_M))

    def test_full_demo_stays_near_in_place_after_fast_steps(self):
        model_path = demo.EXAMPLE_DIR / "a1_minimal.xml"
        distance, height = demo.run_trial(model_path, hold_sec=0.1)

        self.assertLess(abs(distance), 0.35)
        self.assertGreater(height, 0.18)

    def test_mujoco_adapter_applies_command_stiffness_to_position_actuators(self):
        adapter = demo.walk.MujocoA1Adapter(demo.EXAMPLE_DIR / "a1_minimal.xml")
        command = demo.walk.make_position_command(demo.walk.NORMAL_STAND_Q, kp=90.0, kd=4.0)

        adapter.write(command)

        self.assertAlmostEqual(adapter.model.actuator_gainprm[0, 0], 90.0)
        self.assertAlmostEqual(adapter.model.actuator_biasprm[0, 1], -90.0)


if __name__ == "__main__":
    unittest.main()
