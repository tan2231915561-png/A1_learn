import unittest

import torch

from gogo_learn.dreamwaq import evaluation_metrics


class GaitContactMetricsTest(unittest.TestCase):
    def test_one_hz_diagonal_gait_is_distinct_from_same_side_gait(self):
        pattern = torch.tensor([0, 0, 1, 1] * 4 + [0], dtype=torch.float32)
        loads = torch.stack((pattern, 1 - pattern, 1 - pattern, pattern), dim=-1).unsqueeze(1) * 20
        result = evaluation_metrics.foot_contact_gait_diagnostics(
            loads, torch.ones(17, 1, dtype=torch.bool), step_dt=0.25,
        )
        self.assertEqual(result['touchdown_frequency_hz'], [1.0] * 4)
        self.assertEqual(result['contact_pair_agreement']['FL_RR'], 1.0)
        self.assertEqual(result['contact_pair_agreement']['FR_RL'], 1.0)
        self.assertEqual(result['contact_pair_agreement']['FL_RL'], 0.0)
        self.assertEqual(result['sample_count'], 17)

    def test_reset_and_warmup_contacts_cannot_create_extra_touchdowns(self):
        loads = torch.zeros(8, 1, 4)
        loads[0] = 20
        loads[3] = 20
        loads[6:] = 20
        valid = torch.tensor([True, True, True, True, True, False, False, False]).unsqueeze(1)
        result = evaluation_metrics.foot_contact_gait_diagnostics(
            loads, valid, step_dt=0.25, warmup_steps=2,
        )
        self.assertEqual(result['touchdown_frequency_hz'], [2.0] * 4)
        self.assertEqual(result['sample_count'], 3)
        self.assertAlmostEqual(result['duty_factor'][0], 1 / 3, places=6)

    def test_empty_measurement_is_explicitly_unusable(self):
        result = evaluation_metrics.foot_contact_gait_diagnostics(
            torch.zeros(5, 2, 4), torch.zeros(5, 2, dtype=torch.bool), step_dt=0.02,
        )
        self.assertEqual(result['sample_count'], 0)
        self.assertIsNone(result['duty_factor'])
        self.assertIsNone(result['touchdown_frequency_hz'])
