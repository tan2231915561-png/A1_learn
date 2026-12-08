"""Behavior tests for the inference-only heading outer loop."""

import importlib
import importlib.util
import math
import unittest


class HeadingPDControllerTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("training.inference_heading"),
            "Inference heading controller has not been implemented",
        )
        self.controller_class = importlib.import_module("training.inference_heading").HeadingPDController

    def make_controller(self, **kwargs):
        return self.controller_class(**kwargs)

    def test_startup_anchors_actual_heading_and_has_no_initial_turn(self):
        controller = self.make_controller()
        self.assertEqual(controller.update(1.7, 0.0, 0.0, 0.02), 0.0)
        self.assertAlmostEqual(controller.target_heading, 1.7)

    def test_p_gain_corrects_heading_drift(self):
        controller = self.make_controller()
        controller.reset(0.5)
        self.assertAlmostEqual(controller.update(0.2, 0.0, 0.0, 0.02), 0.3)

    def test_default_d_gain_damps_measured_turn_without_heading_error(self):
        controller = self.make_controller()
        controller.reset(0.5)
        self.assertAlmostEqual(controller.update(0.5, 0.5, 0.0, 0.02), -0.1)

    def test_heading_error_uses_shortest_path_across_pi(self):
        controller = self.make_controller()
        controller.reset(-math.pi + 0.1)
        self.assertAlmostEqual(controller.update(math.pi - 0.1, 0.0, 0.0, 0.02), 0.2)
        controller.reset(math.pi - 0.1)
        self.assertAlmostEqual(controller.update(-math.pi + 0.1, 0.0, 0.0, 0.02), -0.2)

    def test_requested_turn_integrates_once_per_tick_then_release_holds_target(self):
        controller = self.make_controller()
        controller.reset(0.0)
        self.assertAlmostEqual(controller.update(0.0, 0.0, 0.5, 0.1), 0.05)
        self.assertAlmostEqual(controller.update(0.0, 0.0, 0.5, 0.1), 0.1)
        self.assertAlmostEqual(controller.update(0.0, 0.0, 0.0, 0.1), 0.1)
        self.assertAlmostEqual(controller.target_heading, 0.1)

    def test_target_wraps_while_rotating_across_pi(self):
        controller = self.make_controller()
        controller.reset(math.pi - 0.02)
        controller.update(math.pi - 0.02, 0.0, 0.5, 0.1)
        self.assertAlmostEqual(controller.target_heading, -math.pi + 0.03)

    def test_output_is_limited_in_both_directions(self):
        controller = self.make_controller(max_yaw=0.3)
        controller.reset(1.0)
        self.assertEqual(controller.update(0.0, -2.0, 0.0, 0.02), 0.3)
        controller.reset(-1.0)
        self.assertEqual(controller.update(0.0, 2.0, 0.0, 0.02), -0.3)

    def test_requested_turn_rate_is_limited_before_integration(self):
        controller = self.make_controller(max_yaw=0.4)
        controller.reset(0.0)
        controller.update(0.0, 0.0, 100.0, 0.1)
        self.assertAlmostEqual(controller.target_heading, 0.04)
        controller.reset(0.0)
        controller.update(0.0, 0.0, -100.0, 0.1)
        self.assertAlmostEqual(controller.target_heading, -0.04)

    def test_stop_reanchors_and_returns_exact_zero_even_during_rotation(self):
        controller = self.make_controller()
        controller.reset(1.0)
        self.assertEqual(controller.update(-0.5, 2.0, 0.8, 0.02, stop=True), 0.0)
        self.assertAlmostEqual(controller.target_heading, -0.5)
        self.assertAlmostEqual(controller.update(-0.4, 0.0, 0.0, 0.02), -0.1)

    def test_reset_discards_previous_heading_target(self):
        controller = self.make_controller()
        controller.reset(2.0)
        controller.reset(-1.0)
        self.assertEqual(controller.update(-1.0, 0.0, 0.0, 0.02), 0.0)

    def test_explicit_gains_are_used(self):
        controller = self.make_controller(kp=2.0, kd=0.4, max_yaw=3.0)
        controller.reset(0.3)
        self.assertAlmostEqual(controller.update(0.1, 0.5, 0.0, 0.02), 0.2)

    def test_zero_gains_and_zero_maximum_are_allowed(self):
        controller = self.make_controller(kp=0.0, kd=0.0, max_yaw=0.0)
        controller.reset(1.0)
        self.assertEqual(controller.update(0.0, 0.5, 1.0, 0.02), 0.0)
        self.assertAlmostEqual(controller.target_heading, 1.0)

    def test_invalid_gains_and_limit_are_rejected(self):
        for name in ("kp", "kd", "max_yaw"):
            for value in (-0.1, math.nan, math.inf, -math.inf):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.make_controller(**{name: value})

    def test_nonfinite_state_and_request_are_rejected(self):
        for index in range(4):
            for value in (math.nan, math.inf, -math.inf):
                values = [0.0, 0.0, 0.0, 0.02]
                values[index] = value
                with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                    self.make_controller().update(*values)
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(reset=value), self.assertRaises(ValueError):
                self.make_controller().reset(value)

    def test_nonpositive_control_timestep_is_rejected(self):
        for dt in (0.0, -0.02):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                self.make_controller().update(0.0, 0.0, 0.0, dt)


if __name__ == "__main__":
    unittest.main()
