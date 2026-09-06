from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from training.compare_dreamwaq_capability import (
    BenchmarkSettings,
    build_result_contract,
    build_evaluator_command,
    compare_candidate,
    parse_checkpoint_spec,
    render_markdown,
    result_row,
    validate_result_contract,
)


def _summary(*, done: int, forward: float, vx: float, lateral_abs: float = 0.08) -> dict:
    return {
        "num_envs": 100,
        "envs_with_done": done,
        "command_x_mean": 0.35,
        "base_vx_mean": vx,
        "integrated_forward_body_mean": forward,
        "integrated_lateral_body_mean": -0.02,
        "integrated_lateral_body_abs_mean": lateral_abs,
        "reward_mean": 0.02,
        "valid_support_fraction": 0.98,
        "front_load_fraction_mean": 0.48,
        "rear_load_fraction_mean": 0.52,
        "com_to_support_center_body_xy_abs_p95_m": [0.15, 0.12],
        "base_roll_abs_mean_rad": 0.05,
        "base_roll_abs_p95_rad": 0.10,
        "base_pitch_abs_mean_rad": 0.06,
        "base_pitch_abs_p95_rad": 0.11,
        "front_stance_width_mean_m": 0.32,
        "rear_stance_width_mean_m": 0.30,
        "foot_centerline_crossing_fraction": 0.001,
        "cenet_velocity_mse_mean": 0.001,
        "nonfinite_reward_count": 0,
        "reward_valid_fraction": 1.0,
    }


class DreamWaQCapabilityBenchmarkTest(unittest.TestCase):
    def test_checkpoint_spec_uses_a_portable_label_path_contract(self) -> None:
        spec = parse_checkpoint_spec("baseline=models/model_100.pt")

        self.assertEqual(spec.label, "baseline")
        self.assertEqual(spec.path, Path("models/model_100.pt"))
        with self.assertRaisesRegex(ValueError, "LABEL=PATH"):
            parse_checkpoint_spec("models/model_100.pt")

    def test_evaluator_command_fixes_all_comparison_conditions(self) -> None:
        settings = BenchmarkSettings(
            task="Task-v0",
            num_envs=100,
            steps=600,
            seed=42,
            command_x=0.35,
            command_y=0.0,
            command_yaw=0.0,
            terrain_cols=20,
            max_level=9,
            terrain_types=None,
            nominal_dynamics=True,
        )
        command = build_evaluator_command(
            python_executable=Path("python.exe"),
            evaluator=Path("evaluate.py"),
            checkpoint=Path("model.pt"),
            level=7,
            summary_json=Path("summary.json"),
            settings=settings,
        )

        self.assertEqual(command[:2], ["python.exe", "evaluate.py"])
        self.assertIn("--checkpoint", command)
        self.assertIn("model.pt", command)
        self.assertIn("--summary-json", command)
        self.assertIn("summary.json", command)
        self.assertIn("--nominal_dynamics", command)
        self.assertEqual(command[command.index("--terrain_rows") + 1], "1")
        self.assertEqual(command[command.index("--terrain_cols") + 1], "20")
        self.assertEqual(command[command.index("--terrain_difficulty_min") + 1], "0.777778")
        self.assertEqual(command[command.index("--terrain_difficulty_max") + 1], "0.777778")

    def test_result_row_derives_explicit_failure_tracking_and_balance_metrics(self) -> None:
        row = result_row("candidate", Path("candidate.pt"), 7, 9, _summary(done=16, forward=2.4, vx=0.24))

        self.assertAlmostEqual(row["termination_fraction"], 0.16)
        self.assertAlmostEqual(row["tracking_error_x_abs"], 0.11)
        self.assertAlmostEqual(row["load_imbalance_abs"], 0.02)
        self.assertEqual(row["level"], 7)
        self.assertAlmostEqual(row["difficulty"], 7 / 9)

    def test_candidate_is_improved_only_with_hard_terrain_gain_and_guardrails(self) -> None:
        baseline = [
            result_row("baseline", Path("a.pt"), 7, 9, _summary(done=26, forward=2.3, vx=0.23)),
            result_row("baseline", Path("a.pt"), 9, 9, _summary(done=36, forward=1.6, vx=0.21)),
        ]
        candidate = [
            result_row("candidate", Path("b.pt"), 7, 9, _summary(done=16, forward=2.5, vx=0.24)),
            result_row("candidate", Path("b.pt"), 9, 9, _summary(done=34, forward=2.0, vx=0.22)),
        ]

        comparison = compare_candidate(baseline, candidate, hard_levels=(7, 9))

        self.assertEqual(comparison["classification"], "improved")
        self.assertLess(comparison["hard_termination_delta_pp"], 0.0)
        self.assertGreater(comparison["hard_forward_relative_change"], 0.05)

    def test_candidate_with_capability_gain_but_excess_drift_is_a_tradeoff(self) -> None:
        baseline = [result_row("baseline", Path("a.pt"), 9, 9, _summary(done=36, forward=1.6, vx=0.21))]
        candidate = [
            result_row(
                "candidate",
                Path("b.pt"),
                9,
                9,
                _summary(done=30, forward=2.0, vx=0.22, lateral_abs=0.25),
            )
        ]

        comparison = compare_candidate(baseline, candidate, hard_levels=(9,))

        self.assertEqual(comparison["classification"], "tradeoff")
        self.assertFalse(comparison["guardrails"]["lateral_drift"])

    def test_baseline_nonfinite_reward_invalidates_the_comparison(self) -> None:
        baseline = [result_row("baseline", Path("a.pt"), 9, 9, _summary(done=36, forward=1.6, vx=0.21))]
        candidate = [result_row("candidate", Path("b.pt"), 9, 9, _summary(done=30, forward=2.0, vx=0.22))]
        baseline[0]["nonfinite_reward_count"] = 1

        comparison = compare_candidate(baseline, candidate, hard_levels=(9,))

        self.assertEqual(comparison["classification"], "invalid")
        self.assertFalse(comparison["guardrails"]["nonfinite"])

    def test_termination_gain_cannot_hide_a_large_forward_regression(self) -> None:
        baseline = [result_row("baseline", Path("a.pt"), 9, 9, _summary(done=36, forward=2.0, vx=0.21))]
        candidate = [result_row("candidate", Path("b.pt"), 9, 9, _summary(done=30, forward=1.0, vx=0.22))]

        comparison = compare_candidate(baseline, candidate, hard_levels=(9,))

        self.assertEqual(comparison["classification"], "tradeoff")
        self.assertFalse(comparison["guardrails"]["hard_forward"])

    def test_tiny_forward_distance_cannot_create_a_relative_capability_gain(self) -> None:
        baseline = [result_row("baseline", Path("a.pt"), 9, 9, _summary(done=10, forward=0.001, vx=0.21))]
        candidate = [result_row("candidate", Path("b.pt"), 9, 9, _summary(done=10, forward=0.002, vx=0.22))]

        comparison = compare_candidate(baseline, candidate, hard_levels=(9,))

        self.assertFalse(comparison["capability_gain"])
        self.assertEqual(comparison["classification"], "not_proven")

    def test_missing_absolute_lateral_metric_is_rejected(self) -> None:
        summary = _summary(done=1, forward=2.0, vx=0.25)
        del summary["integrated_lateral_body_abs_mean"]

        with self.assertRaises(KeyError):
            result_row("candidate", Path("candidate.pt"), 3, 9, summary)

    def test_reuse_contract_rejects_changed_seed_or_checkpoint_hash(self) -> None:
        settings = BenchmarkSettings(seed=42)
        expected = build_result_contract(
            checkpoint=Path("model.pt"),
            checkpoint_sha256="checkpoint-a",
            evaluator=Path("evaluate.py"),
            source_sha256="source-a",
            level=7,
            settings=settings,
            runtime_identity={"python": "python.exe"},
        )
        changed_seed = build_result_contract(
            checkpoint=Path("model.pt"),
            checkpoint_sha256="checkpoint-a",
            evaluator=Path("evaluate.py"),
            source_sha256="source-a",
            level=7,
            settings=BenchmarkSettings(seed=43),
            runtime_identity={"python": "python.exe"},
        )
        changed_checkpoint = dict(expected)
        changed_checkpoint["checkpoint"] = dict(expected["checkpoint"], sha256="checkpoint-b")

        validate_result_contract(expected, expected)
        with self.assertRaisesRegex(ValueError, "contract"):
            validate_result_contract(expected, changed_seed)
        with self.assertRaisesRegex(ValueError, "contract"):
            validate_result_contract(expected, changed_checkpoint)

    def test_finite_terminal_samples_do_not_invalidate_the_comparison(self) -> None:
        baseline = [result_row("baseline", Path("a.pt"), 9, 9, _summary(done=36, forward=1.6, vx=0.21))]
        candidate_row = result_row("candidate", Path("b.pt"), 9, 9, _summary(done=34, forward=1.7, vx=0.22))
        candidate_row["reward_valid_fraction"] = 0.9993

        comparison = compare_candidate(baseline, [candidate_row], hard_levels=(9,))

        self.assertNotEqual(comparison["classification"], "invalid")
        self.assertTrue(comparison["guardrails"]["nonfinite"])
        self.assertTrue(comparison["capability_gain"])

    def test_markdown_report_is_chinese_and_records_reproducibility_contract(self) -> None:
        baseline_row = result_row("baseline", Path("a.pt"), 9, 9, _summary(done=36, forward=1.6, vx=0.21))
        candidate_row = result_row(
            "candidate",
            Path("b.pt"),
            9,
            9,
            _summary(done=30, forward=2.0, vx=0.22, lateral_abs=0.25),
        )
        report = {
            "schema": "dreamwaq_capability_benchmark/v2",
            "settings": {
                "seed": 42,
                "levels": [0, 3, 5, 7, 9],
                "hard_levels": [7, 9],
                "num_envs": 100,
                "steps": 600,
                "command_x": 0.35,
                "command_y": 0.0,
                "command_yaw": 0.0,
                "nominal_dynamics": True,
            },
            "baseline": "baseline",
            "rows": [baseline_row, candidate_row],
            "comparisons": [compare_candidate([baseline_row], [candidate_row], hard_levels=(9,))],
        }

        markdown = render_markdown(report)

        self.assertIn("# DreamWaQ 能力基准报告", markdown)
        self.assertIn("随机种子", markdown)
        self.assertIn("原始指标", markdown)
        self.assertIn("未通过保护条件", markdown)
        self.assertIn("绝对横漂", markdown)


if __name__ == "__main__":
    unittest.main()
