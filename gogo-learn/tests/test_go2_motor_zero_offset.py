from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


def load_event():
    path = Path(__file__).resolve().parents[1] / "isaaclab_ext/a1_locomotion/go2_motor_zero_offset.py"
    if not path.exists():
        raise AssertionError("GO2 zero-offset startup event is not implemented")
    spec = importlib.util.spec_from_file_location("go2_motor_zero_offset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.randomize_go2_motor_zero_offset


class Motor:
    def __init__(self, count):
        self.encoder_bias = torch.full((count, 12), 0.098)

    def update_encoder_bias(self, value):
        self.encoder_bias = value


class Go2MotorZeroOffsetTest(unittest.TestCase):
    def env(self, count):
        motor = Motor(count)
        env = SimpleNamespace(scene={"robot": SimpleNamespace(actuators={"base_legs": motor})})
        return env, motor

    def test_replaces_fitted_bias_with_centered_independent_offsets(self):
        event = load_event()
        env, motor = self.env(2048)
        torch.manual_seed(42)
        event(env, None)
        offsets = motor.encoder_bias
        self.assertEqual(offsets.shape, (2048, 12))
        self.assertTrue(torch.all(offsets >= -0.035))
        self.assertTrue(torch.all(offsets <= 0.035))
        self.assertLess(abs(float(offsets.mean())), 0.001)
        self.assertTrue(torch.all(offsets.std(dim=0) > 0.018))
        self.assertFalse(torch.equal(offsets[0], offsets[1]))
        self.assertFalse(torch.equal(offsets[:, 0], offsets[:, 1]))

    def test_updates_only_selected_environments(self):
        event = load_event()
        env, motor = self.env(4)
        event(env, torch.tensor([1, 3]), offset_range=(0.02, 0.02))
        torch.testing.assert_close(motor.encoder_bias[[1, 3]], torch.full((2, 12), 0.02))
        torch.testing.assert_close(motor.encoder_bias[[0, 2]], torch.full((2, 12), 0.098))

    def test_empty_selection_does_not_change_bias(self):
        event = load_event()
        env, motor = self.env(4)
        before = motor.encoder_bias.clone()
        event(env, [])
        torch.testing.assert_close(motor.encoder_bias, before)

    def test_invalid_ranges_are_rejected_before_mutation(self):
        event = load_event()
        env, motor = self.env(4)
        before = motor.encoder_bias.clone()
        for bounds in ((0.035, -0.035), (float("nan"), 0.035), (-0.035, float("inf"))):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                event(env, None, offset_range=bounds)
        torch.testing.assert_close(motor.encoder_bias, before)


if __name__ == "__main__":
    unittest.main()
