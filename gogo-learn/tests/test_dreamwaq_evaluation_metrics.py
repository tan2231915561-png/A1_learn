from __future__ import annotations

import math
import unittest
from pathlib import Path

import torch
import gogo_learn.dreamwaq.evaluation_metrics as evaluation_metrics

from gogo_learn.dreamwaq.evaluation_metrics import (
    com_to_support_center_body_xy,
    first_episode_body_displacement,
    first_episode_valid_mask,
    foot_stance_widths_body_yaw,
    load_fractions,
    load_weighted_support_center_xy,
    masked_tensor_mean,
    valid_load_fraction_mean,
    validate_body_masses,
    vertical_foot_loads,
    whole_body_com,
)


class DreamWaQEvaluationMetricsTest(unittest.TestCase):
    def test_body_tracking_velocity_uses_angular_yaw_instead_of_linear_z(self) -> None:
        metric = getattr(evaluation_metrics, "body_tracking_velocity", None)
        self.assertTrue(callable(metric), "body tracking must distinguish angular yaw from vertical velocity")
        linear = torch.tensor([[1.0, 2.0, 99.0], [-1.0, -2.0, -99.0]])
        angular = torch.tensor([[4.0, 5.0, 0.3], [6.0, 7.0, -0.4]])
        self.assertTrue(torch.allclose(metric(linear, angular), torch.tensor([[1.0, 2.0, 0.3], [-1.0, -2.0, -0.4]])))

    def test_yaw_drift_unwraps_crossings_and_excludes_warmup_and_reset(self) -> None:
        metric = getattr(evaluation_metrics, "masked_yaw_drift", None)
        self.assertTrue(callable(metric), "yaw drift must unwrap adjacent angles within the measurement window")
        yaw = torch.tensor([[0.0, 0.0], [3.1, -3.1], [-3.1, 3.1], [-3.0, 0.0], [0.0, 2.0]])
        valid = torch.tensor([[False, False], [True, True], [True, True], [True, False], [False, False]])
        drift, has_pairs = metric(yaw, valid)
        self.assertTrue(torch.allclose(drift, torch.tensor([2 * math.pi - 6.1, -(2 * math.pi - 6.2)]), atol=1e-6))
        self.assertTrue(bool(has_pairs.all()))

    def test_yaw_drift_preserves_multiple_revolutions(self) -> None:
        metric = getattr(evaluation_metrics, "masked_yaw_drift", None)
        self.assertTrue(callable(metric))
        unwrapped = torch.arange(10, dtype=torch.float64).unsqueeze(1)
        yaw = torch.atan2(torch.sin(unwrapped), torch.cos(unwrapped))
        drift, _ = metric(yaw, torch.ones_like(yaw, dtype=torch.bool))
        self.assertAlmostEqual(drift.item(), 9.0)

    def test_window_diagnostics_excludes_startup_and_reports_opposite_drift(self) -> None:
        metric = getattr(evaluation_metrics, "locomotion_window_diagnostics", None)
        self.assertTrue(callable(metric), "steady state diagnostics must retain per-environment drift")
        velocity = torch.tensor([[[99.0, 99.0, 99.0], [99.0, 99.0, 99.0]],
                                 [[0.6, 0.02, 0.1], [0.6, -0.02, -0.1]],
                                 [[0.6, 0.02, 0.1], [0.6, -0.02, -0.1]],
                                 [[99.0, 99.0, 99.0], [99.0, 99.0, 99.0]]])
        rpy = torch.zeros(4, 2, 3)
        rpy[:, :, 2] = torch.tensor([[2.0, -2.0], [0.0, 0.0], [0.01, -0.01], [2.0, -2.0]])
        valid = torch.tensor([[True, True], [True, True], [True, True], [False, False]])
        result = metric(velocity, torch.zeros_like(velocity), rpy, valid, step_dt=0.1, warmup_steps=1)
        self.assertAlmostEqual(result["base_vx_mean_m_s"], 0.6, places=6)
        self.assertAlmostEqual(result["base_wz_mean_rad_s"], 0.0)
        self.assertAlmostEqual(result["yaw_delta_abs_mean_rad"], 0.01, places=6)
        self.assertAlmostEqual(result["base_vy_rms_m_s"], 0.02, places=6)
        self.assertEqual(result["sample_count"], 4)
        self.assertAlmostEqual(result["per_env"][0]["base_wz_mean_rad_s"], 0.1, places=6)
        self.assertAlmostEqual(result["per_env"][1]["base_wz_mean_rad_s"], -0.1, places=6)
        self.assertAlmostEqual(result["per_env"][0]["yaw_duration_s"], 0.1)

    def test_evaluator_resets_before_recording_rollout_start(self) -> None:
        evaluator = (Path(__file__).resolve().parents[1] / "training/evaluate_dreamwaq_locomotion.py").read_text(
            encoding="utf-8"
        )

        reset_index = evaluator.index("env.reset()")
        start_index = evaluator.index("start_pos = robot.data.root_pos_w[:, :2].clone()")
        self.assertLess(reset_index, start_index)

    def test_evaluator_integrates_world_velocity_for_displacement(self) -> None:
        evaluator = (Path(__file__).resolve().parents[1] / "training/evaluate_dreamwaq_locomotion.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("world_velocity_samples", evaluator)
        self.assertIn("robot.data.root_lin_vel_w", evaluator)
        self.assertIn("integrated_displacement", evaluator)
        self.assertIn("root_yaw_samples", evaluator)
        self.assertIn("world_vx_mean", evaluator)
        self.assertIn("body_integrated_displacement", evaluator)
        self.assertIn("integrated_forward_body_mean", evaluator)
        self.assertIn("integrated_lateral_body_abs_mean", evaluator)
        self.assertIn("first_episode_valid_mask", evaluator)
        self.assertIn("first_episode_body_displacement", evaluator)

    def test_evaluator_reports_structured_summary_and_posture_metrics(self) -> None:
        evaluator = (Path(__file__).resolve().parents[1] / "training/evaluate_dreamwaq_locomotion.py").read_text(
            encoding="utf-8"
        )

        self.assertIn('parser.add_argument("--summary-json"', evaluator)
        self.assertIn("root_rpy_samples", evaluator)
        self.assertIn('"base_roll_abs_mean_rad"', evaluator)
        self.assertIn('"base_roll_abs_p95_rad"', evaluator)
        self.assertIn('"base_pitch_abs_mean_rad"', evaluator)
        self.assertIn('"base_pitch_abs_p95_rad"', evaluator)
        self.assertIn("json.dumps(summary", evaluator)

    def test_evaluator_excludes_nonfinite_terminal_rewards_from_summary(self) -> None:
        evaluator = (Path(__file__).resolve().parents[1] / "training/evaluate_dreamwaq_locomotion.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("reward_valid_samples", evaluator)
        self.assertIn("nonfinite_reward_count", evaluator)
        self.assertIn("nonfinite_reward_terms", evaluator)
        self.assertIn("reward_manager._step_reward", evaluator)
        self.assertIn("metric_sample_valid", evaluator)

    def test_evaluator_always_collects_support_metrics_with_actual_masses(self) -> None:
        evaluator = (Path(__file__).resolve().parents[1] / "training/evaluate_dreamwaq_locomotion.py").read_text(
            encoding="utf-8"
        )

        self.assertIn('CANONICAL_FOOT_BODY_NAMES = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]', evaluator)
        self.assertRegex(
            evaluator,
            r"contact_sensor\.find_bodies\(\s*CANONICAL_FOOT_BODY_NAMES,\s*preserve_order=True",
        )
        self.assertIn("contact_foot_names != CANONICAL_FOOT_BODY_NAMES", evaluator)
        self.assertIn("robot.root_physx_view.get_masses()", evaluator)
        self.assertEqual(evaluator.count("robot.root_physx_view.get_masses()"), 1)
        self.assertLess(
            evaluator.index("robot.root_physx_view.get_masses()"),
            evaluator.index("with torch.inference_mode():"),
        )
        self.assertIn("validate_body_masses(body_masses)", evaluator)
        self.assertIn("validate_masses=False", evaluator)
        self.assertIn("metric_sample_valid_values = first_episode_valid_mask", evaluator)
        self.assertIn("done_samples.append", evaluator)
        self.assertIn("masked_tensor_mean(", evaluator)
        self.assertNotIn("all(torch.isfinite", evaluator)
        self.assertIn('"foot_vertical_load_mean_n"', evaluator)
        self.assertIn('"front_load_fraction_mean"', evaluator)
        self.assertIn('"rear_load_fraction_mean"', evaluator)
        self.assertIn('"left_load_fraction_mean"', evaluator)
        self.assertIn('"right_load_fraction_mean"', evaluator)
        self.assertIn('"whole_body_com_height_mean_m"', evaluator)
        self.assertIn('"com_to_support_center_body_xy_mean_m"', evaluator)
        self.assertIn('"com_to_support_center_body_xy_std_m"', evaluator)
        self.assertIn('"com_to_support_center_body_xy_abs_p95_m"', evaluator)
        self.assertIn('"valid_support_fraction"', evaluator)
        self.assertIn("support_offset_mean = None", evaluator)
        self.assertIn("valid_load_fraction_mean(", evaluator)

    def test_equal_loads_preserve_canonical_order_and_split_evenly(self) -> None:
        net_forces_w = torch.tensor(
            [[[3.0, -4.0, 10.0], [0.0, 0.0, 10.0], [1.0, 2.0, 10.0], [-1.0, -2.0, 10.0]]]
        )

        loads = vertical_foot_loads(net_forces_w)
        fractions, valid = load_fractions(loads)

        self.assertTrue(torch.equal(loads, torch.tensor([[10.0, 10.0, 10.0, 10.0]])))
        self.assertTrue(torch.equal(loads.mean(dim=0), torch.tensor([10.0, 10.0, 10.0, 10.0])))
        self.assertTrue(torch.allclose(fractions, torch.full((1, 4), 0.5)))
        self.assertTrue(torch.equal(valid, torch.tensor([True])))

    def test_vertical_loads_clamp_downward_force_to_zero(self) -> None:
        net_forces_w = torch.tensor([[[0.0, 0.0, -7.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])

        loads = vertical_foot_loads(net_forces_w)

        self.assertTrue(torch.equal(loads, torch.tensor([[0.0, 3.0, 0.0, 1.0]])))

    def test_front_heavy_load_has_expected_front_rear_fractions(self) -> None:
        loads = torch.tensor([[30.0, 30.0, 10.0, 10.0]])

        fractions, valid = load_fractions(loads)

        expected = torch.tensor([[0.75, 0.25, 0.50, 0.50]])
        self.assertTrue(torch.allclose(fractions, expected))
        self.assertTrue(bool(valid.item()))

    def test_left_right_load_distribution_uses_fl_fr_rl_rr_order(self) -> None:
        loads = torch.tensor([[20.0, 5.0, 30.0, 5.0]])

        fractions, valid = load_fractions(loads)

        expected = torch.tensor([[25.0 / 60.0, 35.0 / 60.0, 50.0 / 60.0, 10.0 / 60.0]])
        self.assertTrue(torch.allclose(fractions, expected))
        self.assertTrue(bool(valid.item()))

    def test_whole_body_com_uses_actual_body_masses(self) -> None:
        body_com_pos_w = torch.tensor(
            [[[0.0, 0.0, 0.0], [2.0, 4.0, 1.0], [4.0, 0.0, 2.0]]]
        )
        body_masses = torch.tensor([[1.0, 2.0, 1.0]])

        com_w = whole_body_com(body_com_pos_w, body_masses)

        self.assertTrue(torch.allclose(com_w, torch.tensor([[2.0, 2.0, 1.0]])))

    def test_whole_body_com_rejects_nonpositive_and_nonfinite_masses(self) -> None:
        body_com_pos_w = torch.zeros(1, 2, 3)

        for body_masses in (
            torch.tensor([[0.0, 1.0]]),
            torch.tensor([[-1.0, 2.0]]),
            torch.tensor([[float("nan"), 1.0]]),
        ):
            with self.subTest(body_masses=body_masses):
                with self.assertRaises(ValueError):
                    validate_body_masses(body_masses)
                with self.assertRaises(ValueError):
                    whole_body_com(body_com_pos_w, body_masses)

    def test_yaw_rotation_reports_forward_and_left_body_offsets(self) -> None:
        half_sqrt_two = math.sqrt(0.5)
        com_w = torch.tensor([[0.0, 1.0, 0.4], [-1.0, 0.0, 0.4]])
        support_center_xy_w = torch.zeros(2, 2)
        root_quat_w = torch.tensor(
            [
                [half_sqrt_two, 0.0, 0.0, half_sqrt_two],
                [half_sqrt_two, 0.0, 0.0, half_sqrt_two],
            ]
        )

        offsets_b = com_to_support_center_body_xy(com_w, support_center_xy_w, root_quat_w)

        self.assertTrue(torch.allclose(offsets_b[0], torch.tensor([1.0, 0.0]), atol=1.0e-6))
        self.assertTrue(torch.allclose(offsets_b[1], torch.tensor([0.0, 1.0]), atol=1.0e-6))

    def test_stance_widths_use_fl_fr_rl_rr_and_report_crossing(self) -> None:
        foot_pos_w = torch.tensor(
            [[[0.2, 0.16, 0.0], [0.2, -0.16, 0.0], [-0.2, 0.14, 0.0], [-0.2, -0.14, 0.0]]]
        )
        root_pos_w = torch.zeros(1, 3)
        root_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

        front, rear, crossed = foot_stance_widths_body_yaw(foot_pos_w, root_pos_w, root_quat_w)

        self.assertTrue(torch.allclose(front, torch.tensor([0.32])))
        self.assertTrue(torch.allclose(rear, torch.tensor([0.28])))
        self.assertFalse(bool(crossed.item()))

    def test_stance_widths_mark_any_leg_across_centerline(self) -> None:
        foot_pos_w = torch.tensor(
            [[[0.2, -0.01, 0.0], [0.2, -0.16, 0.0], [-0.2, 0.14, 0.0], [-0.2, -0.14, 0.0]]]
        )

        _, _, crossed = foot_stance_widths_body_yaw(
            foot_pos_w,
            torch.zeros(1, 3),
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        )

        self.assertTrue(bool(crossed.item()))

    def test_zero_load_is_finite_and_marks_support_invalid(self) -> None:
        loads = torch.zeros(2, 4)
        foot_pos_w = torch.tensor(
            [
                [[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]],
                [[2.0, 2.0, 0.0], [2.0, -2.0, 0.0], [-2.0, 2.0, 0.0], [-2.0, -2.0, 0.0]],
            ]
        )

        fractions, fraction_valid = load_fractions(loads)
        support_center_xy_w, support_valid = load_weighted_support_center_xy(foot_pos_w, loads)

        self.assertTrue(torch.isfinite(fractions).all())
        self.assertTrue(torch.isfinite(support_center_xy_w).all())
        self.assertFalse(fraction_valid.any())
        self.assertFalse(support_valid.any())

    def test_asymmetric_load_has_expected_support_center(self) -> None:
        foot_pos_w = torch.tensor(
            [[[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]]]
        )
        loads = torch.tensor([[4.0, 1.0, 2.0, 1.0]])

        support_center_xy_w, valid = load_weighted_support_center_xy(foot_pos_w, loads)

        self.assertTrue(torch.allclose(support_center_xy_w, torch.tensor([[0.25, 0.5]])))
        self.assertTrue(bool(valid.item()))

    def test_masked_tensor_mean_excludes_done_reset_samples(self) -> None:
        values = torch.tensor(
            [
                [[10.0, 20.0], [1000.0, 2000.0]],
                [[30.0, 40.0], [3000.0, 4000.0]],
            ]
        )
        dones = torch.tensor([[False, True], [False, True]])

        mean, has_valid = masked_tensor_mean(values, ~dones)

        self.assertTrue(torch.allclose(mean, torch.tensor([20.0, 30.0])))
        self.assertTrue(bool(has_valid.item()))

    def test_masked_tensor_mean_all_done_is_finite_and_invalid(self) -> None:
        values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        metric_sample_valid = torch.zeros(2, 2, dtype=torch.bool)

        mean, has_valid = masked_tensor_mean(values, metric_sample_valid)

        self.assertTrue(torch.isfinite(mean).all())
        self.assertFalse(bool(has_valid.item()))

    def test_first_episode_mask_excludes_terminal_and_all_post_reset_samples(self) -> None:
        dones = torch.tensor(
            [
                [False, False, True],
                [True, False, False],
                [False, False, False],
                [False, True, False],
            ]
        )

        valid = first_episode_valid_mask(dones)

        expected = torch.tensor(
            [
                [True, True, False],
                [False, True, False],
                [False, True, False],
                [False, False, False],
            ]
        )
        self.assertTrue(torch.equal(valid, expected))

    def test_first_episode_displacement_ignores_post_reset_motion_and_uses_initial_yaw(self) -> None:
        world_velocity = torch.tensor(
            [
                [[0.0, 1.0], [1.0, 0.0]],
                [[100.0, 100.0], [1.0, 0.0]],
                [[-100.0, -100.0], [1.0, 0.0]],
            ]
        )
        valid = torch.tensor(
            [
                [True, True],
                [False, True],
                [False, True],
            ]
        )
        initial_yaw = torch.tensor([math.pi / 2.0, 0.0])

        displacement = first_episode_body_displacement(
            world_velocity,
            valid,
            step_dt=0.1,
            initial_yaw=initial_yaw,
        )

        self.assertTrue(torch.allclose(displacement[0], torch.tensor([0.1, 0.0]), atol=1.0e-6))
        self.assertTrue(torch.allclose(displacement[1], torch.tensor([0.3, 0.0]), atol=1.0e-6))

    def test_load_fraction_mean_excludes_invalid_support_samples(self) -> None:
        fractions = torch.tensor(
            [
                [[0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 0.0]],
                [[0.75, 0.25, 0.5, 0.5], [0.0, 0.0, 0.0, 0.0]],
            ]
        )
        valid = torch.tensor([[True, False], [True, False]])

        mean, has_valid = valid_load_fraction_mean(fractions, valid)
        empty_mean, empty_has_valid = valid_load_fraction_mean(torch.zeros(1, 2, 4), torch.zeros(1, 2, dtype=torch.bool))

        self.assertTrue(torch.allclose(mean, torch.tensor([0.625, 0.375, 0.5, 0.5])))
        self.assertTrue(bool(has_valid.item()))
        self.assertTrue(torch.isfinite(empty_mean).all())
        self.assertFalse(bool(empty_has_valid.item()))

if __name__ == "__main__":
    unittest.main()
