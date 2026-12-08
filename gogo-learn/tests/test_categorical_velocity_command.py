from __future__ import annotations

import unittest

import torch

from isaaclab_ext.a1_locomotion.velocity_command_sampling import sample_velocity_categories


class CategoricalVelocityCommandTest(unittest.TestCase):
    def test_sampler_accepts_balanced_flatstart_category_probabilities(self) -> None:
        torch.manual_seed(17)
        probabilities = (0.20, 0.20, 0.125, 0.15, 0.125, 0.20)

        _, category = sample_velocity_categories(
            100_000,
            device="cpu",
            lin_vel_x=(-0.30, 0.65),
            lin_vel_y=(-0.25, 0.25),
            ang_vel_z=(-0.60, 0.60),
            min_abs_x=0.10,
            min_abs_y=0.08,
            min_abs_yaw=0.12,
            probabilities=probabilities,
        )

        observed = torch.bincount(category, minlength=6).float() / category.numel()
        self.assertTrue(torch.allclose(observed, torch.tensor(probabilities), atol=0.01))

    def test_sampler_balances_forward_and_reverse_signs(self) -> None:
        torch.manual_seed(19)

        command, category = sample_velocity_categories(
            100_000,
            device="cpu",
            lin_vel_x=(-0.30, 0.65),
            lin_vel_y=(-0.25, 0.25),
            ang_vel_z=(-0.60, 0.60),
            min_abs_x=0.10,
            min_abs_y=0.08,
            min_abs_yaw=0.12,
        )

        active_x = torch.isin(category, torch.tensor([1, 4, 5]))
        positive_fraction = (command[active_x, 0] > 0.0).float().mean()
        self.assertAlmostEqual(float(positive_fraction), 0.50, delta=0.02)

    def test_sampler_guarantees_pure_and_mixed_command_families(self) -> None:
        torch.manual_seed(7)
        command, category = sample_velocity_categories(
            100_000,
            device="cpu",
            lin_vel_x=(-0.30, 0.65),
            lin_vel_y=(-0.25, 0.25),
            ang_vel_z=(-0.60, 0.60),
            min_abs_x=0.10,
            min_abs_y=0.08,
            min_abs_yaw=0.12,
        )

        expected = (0.10, 0.20, 0.15, 0.20, 0.15, 0.20)
        observed = torch.bincount(category, minlength=6).float() / category.numel()
        self.assertTrue(torch.allclose(observed, torch.tensor(expected), atol=0.01))
        self.assertTrue(torch.equal(command[category == 0], torch.zeros_like(command[category == 0])))
        self.assertTrue(torch.all(command[category == 1, 1:] == 0.0))
        self.assertTrue(torch.all(command[category == 2, 0] == 0.0))
        self.assertTrue(torch.all(command[category == 2, 2] == 0.0))
        self.assertTrue(torch.all(command[category == 3, :2] == 0.0))
        self.assertTrue(torch.all(command[category == 4, 2] == 0.0))
        active = category != 0
        self.assertTrue(torch.all((command[active, 0].abs() >= 0.10) | (command[active, 0] == 0.0)))
        self.assertTrue(torch.all((command[active, 1].abs() >= 0.08) | (command[active, 1] == 0.0)))
        self.assertTrue(torch.all((command[active, 2].abs() >= 0.12) | (command[active, 2] == 0.0)))

    def test_sampler_preserves_asymmetric_forward_range_while_excluding_dead_zone(self) -> None:
        torch.manual_seed(11)
        command, category = sample_velocity_categories(
            100_000,
            device="cpu",
            lin_vel_x=(-0.30, 0.65),
            lin_vel_y=(-0.25, 0.25),
            ang_vel_z=(-0.60, 0.60),
            min_abs_x=0.10,
            min_abs_y=0.08,
            min_abs_yaw=0.12,
        )
        active_x = torch.isin(category, torch.tensor([1, 4, 5]))
        self.assertTrue(torch.all(command[active_x, 0].abs() >= 0.10))
        self.assertGreater(float(command[active_x, 0].max()), 0.60)
        self.assertLess(float(command[active_x, 0].min()), -0.25)

    def test_sampler_allows_teleop_to_freeze_all_command_ranges_at_zero(self) -> None:
        command, _ = sample_velocity_categories(
            32,
            device="cpu",
            lin_vel_x=(0.0, 0.0),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
            min_abs_x=0.10,
            min_abs_y=0.08,
            min_abs_yaw=0.12,
        )

        self.assertTrue(torch.equal(command, torch.zeros_like(command)))


if __name__ == "__main__":
    unittest.main()
