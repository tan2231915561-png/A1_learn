from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


class SustainedBaseContactTest(unittest.TestCase):
    def setUp(self):
        module_path = Path(__file__).resolve().parents[1] / "gogo_learn/dreamwaq/contact_termination.py"
        self.assertTrue(module_path.is_file(), "Sustained base-contact termination is not implemented")
        spec = importlib.util.spec_from_file_location("contact_termination_under_test", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.terminate = module.sustained_base_contact
        self.sensor = SimpleNamespace(
            cfg=SimpleNamespace(track_air_time=True, force_threshold=1.0),
            data=SimpleNamespace(current_contact_time=torch.zeros(4, 3)),
        )
        self.env = SimpleNamespace(scene=SimpleNamespace(sensors={"contact_forces": self.sensor}))
        self.selector = SimpleNamespace(name="contact_forces", body_ids=[1])

    def compute(self, duration_s=1.0, threshold=1.0):
        return self.terminate(self.env, threshold=threshold, duration_s=duration_s, sensor_cfg=self.selector)

    def test_terminates_only_after_one_second_for_trunk(self):
        self.sensor.data.current_contact_time[:, 1] = torch.tensor([0.0, 0.2, 1.0, 1.002])
        self.sensor.data.current_contact_time[:, [0, 2]] = 10.0
        self.assertEqual(self.compute().tolist(), [False, False, False, True])

    def test_interrupted_contact_and_reset_do_not_accumulate(self):
        self.sensor.data.current_contact_time[:, 1] = 0.8
        self.assertFalse(self.compute().any())
        self.sensor.data.current_contact_time[:, 1] = 0.0  # sensor detachment
        self.assertFalse(self.compute().any())
        self.sensor.data.current_contact_time[:, 1] = 0.3
        self.assertFalse(self.compute().any())
        self.sensor.data.current_contact_time[:, 1] = 1.2
        self.assertTrue(self.compute().all())
        self.sensor.data.current_contact_time[0] = 0.0  # partial sensor reset
        self.assertEqual(self.compute().tolist(), [False, True, True, True])

    def test_stale_force_history_cannot_extend_current_contact(self):
        self.sensor.data.net_forces_w_history = torch.full((4, 3, 3, 3), 100.0)
        self.assertFalse(self.compute().any())

    def test_zero_duration_remains_a_current_contact_check(self):
        self.sensor.data.current_contact_time[:, 1] = torch.tensor([0.0, 0.002, 0.0, 0.02])
        self.assertEqual(self.compute(duration_s=0.0).tolist(), [False, True, False, True])

    def test_invalid_duration_is_rejected(self):
        for duration in (-1.0, float("nan"), float("inf")):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                self.compute(duration_s=duration)

    def test_mismatched_force_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            self.compute(threshold=5.0)

    def test_missing_contact_timer_is_rejected(self):
        self.sensor.cfg.track_air_time = False
        with self.assertRaises(ValueError):
            self.compute()
        self.sensor.cfg.track_air_time = True
        self.sensor.data.current_contact_time = None
        with self.assertRaises(ValueError):
            self.compute()


if __name__ == "__main__":
    unittest.main()
