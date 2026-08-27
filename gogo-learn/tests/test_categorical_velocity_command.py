from __future__ import annotations

import unittest

import torch

from isaaclab_ext.a1_locomotion.velocity_command_sampling import sample_velocity_categories


class CategoricalVelocityCommandTest(unittest.TestCase):
    def test_sampler_guarantees_pure_and_mixed_command_families(self) -> None:
        torch.manual_seed(7)
        command, category = sample_velocity_categories(
            100_000,
            device="cpu",
            lin_vel_x=(-0.30, 0.65),
            lin_vel_y=(-0.25, 0.25),
            ang_vel_z=(-0.60, 0.60),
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


if __name__ == "__main__":
    unittest.main()
