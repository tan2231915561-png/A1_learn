import json
import math
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis.pure_yaw_counterfactual import (  # noqa: E402
    CANONICAL_FEET,
    CANONICAL_JOINTS,
    canonicalize_upstream_a1,
    classify_comparison,
    interpret_classification,
    load_trajectory,
    score_trajectory,
    time_weighted_mean,
)


def _sample(t: float, *, lifted: bool, yaw_sign: float = 1.0) -> dict:
    phase = int(round(t / 0.1)) % 2
    contacts = [phase == 1, phase == 0, phase == 0, phase == 1] if lifted else [True] * 4
    z = [0.06 if not contact else 0.012 for contact in contacts]
    foot_v = [[0.05, 0.0, 0.0] if not contact else [0.0, 0.0, 0.0] for contact in contacts]
    if not lifted:
        foot_v = [[0.08, 0.0, 0.0] for _ in contacts]
    return {
        "t": t,
        "command_b": [0.0, 0.0, 0.4 * yaw_sign],
        "base_lin_vel_b": [0.0, 0.0, 0.0],
        "base_ang_vel_b": [0.0, 0.0, 0.4 * yaw_sign],
        "base_rpy": [0.01, -0.01, 0.4 * yaw_sign * t],
        "base_height": 0.30,
        "foot_pos_w": [[0.2, 0.1, value] for value in z],
        "foot_vel_w": foot_v,
        "foot_contact": contacts,
        "joint_pos": [0.0] * 12,
        "joint_vel": [0.0] * 12,
        "joint_torque": [0.0] * 12,
    }


def _write_trace(path: Path, samples: list[dict]) -> None:
    metadata = {
        "schema": "a1_pure_yaw_trajectory/v1",
        "controller": "test",
        "source": "synthetic",
        "feet_order": list(CANONICAL_FEET),
        "joint_order": list(CANONICAL_JOINTS),
        "frame": {"world": "x-forward,y-left,z-up", "body": "x-forward,y-left,z-up"},
    }
    path.write_text(
        "\n".join(json.dumps(record) for record in [{"metadata": metadata}, *samples]) + "\n",
        encoding="utf-8",
    )


class PureYawCounterfactualTest(unittest.TestCase):
    def test_time_weighted_mean_handles_irregular_sampling(self) -> None:
        self.assertAlmostEqual(time_weighted_mean([0.0, 0.1, 1.0], [0.0, 0.0, 1.0]), 0.45)

    def test_interpretation_tracks_computed_classification(self) -> None:
        text = interpret_classification("objective_favors_dragging_motion")
        self.assertIn("proxy favors the dragging", text)
        self.assertNotIn("below the decision margin", text)

    def test_comparison_decision_uses_ten_percent_margin(self) -> None:
        self.assertEqual(classify_comparison(1.05, 1.00), "insufficient_reward_margin")
        self.assertEqual(classify_comparison(1.20, 1.00), "objective_favors_lifted_motion")
        self.assertEqual(classify_comparison(1.00, 1.20), "objective_favors_dragging_motion")

    def test_upstream_leg_major_order_maps_by_name(self) -> None:
        feet = ["FR", "FL", "RR", "RL"]
        joints = list(range(12))
        mapped_feet, mapped_joints = canonicalize_upstream_a1(feet, joints)

        self.assertEqual(mapped_feet, ["FL", "FR", "RL", "RR"])
        self.assertEqual(mapped_joints, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])

    def test_schema_loads_canonical_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            _write_trace(path, [_sample(0.0, lifted=True), _sample(0.02, lifted=True)])
            trace = load_trajectory(path)

        self.assertEqual(trace.metadata["feet_order"], list(CANONICAL_FEET))
        self.assertEqual(len(trace.samples), 2)

    def test_schema_rejects_non_monotonic_time(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            _write_trace(path, [_sample(0.02, lifted=True), _sample(0.01, lifted=True)])
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                load_trajectory(path)

    def test_schema_rejects_non_finite_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            sample = _sample(0.0, lifted=True)
            sample["base_height"] = math.nan
            _write_trace(path, [sample, _sample(0.02, lifted=True)])
            with self.assertRaisesRegex(ValueError, "finite"):
                load_trajectory(path)

    def test_schema_rejects_ambiguous_frame(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            _write_trace(path, [_sample(0.0, lifted=True), _sample(0.02, lifted=True)])
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            records[0]["metadata"]["frame"]["world"] = "unknown"
            path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frame"):
                load_trajectory(path)

    def test_lifted_yaw_beats_dragging_for_both_command_signs(self) -> None:
        for yaw_sign in (-1.0, 1.0):
            with self.subTest(yaw_sign=yaw_sign), tempfile.TemporaryDirectory() as directory:
                lifted_path = Path(directory) / "lifted.jsonl"
                drag_path = Path(directory) / "drag.jsonl"
                times = [index * 0.02 for index in range(100)]
                _write_trace(lifted_path, [_sample(t, lifted=True, yaw_sign=yaw_sign) for t in times])
                _write_trace(drag_path, [_sample(t, lifted=False, yaw_sign=yaw_sign) for t in times])

                lifted = score_trajectory(load_trajectory(lifted_path))
                drag = score_trajectory(load_trajectory(drag_path))

            self.assertGreater(lifted.cross_controller_total_per_second, drag.cross_controller_total_per_second)
            self.assertGreater(lifted.terms["swing_clearance_proxy"].raw_mean, drag.terms["swing_clearance_proxy"].raw_mean)
            self.assertLess(lifted.terms["contact_slide"].raw_mean, drag.terms["contact_slide"].raw_mean)

    def test_policy_action_cost_is_not_part_of_cross_controller_total(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            samples = [_sample(index * 0.02, lifted=True) for index in range(10)]
            for index, sample in enumerate(samples):
                sample["policy_action"] = [float(index)] * 12
            _write_trace(path, samples)
            report = score_trajectory(load_trajectory(path))

        self.assertIn("policy_action_rate", report.diagnostic_terms)
        self.assertNotIn("policy_action_rate", report.terms)


if __name__ == "__main__":
    unittest.main()
