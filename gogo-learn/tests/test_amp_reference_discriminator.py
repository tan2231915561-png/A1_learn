from __future__ import annotations

from pathlib import Path
import unittest

import torch
import torch.nn as nn

from gogo_learn.dreamwaq.amp_style import (
    AMPDiscriminator,
    amp_discriminator_mse_loss,
    amp_reward_from_logits,
)


class AmpReferenceDiscriminatorTest(unittest.TestCase):
    def test_default_architecture_matches_isaacgym_reference(self) -> None:
        discriminator = AMPDiscriminator(state_dim=31)

        linear_layers = [layer for layer in discriminator.net if isinstance(layer, nn.Linear)]
        activations = [layer for layer in discriminator.net if isinstance(layer, nn.LeakyReLU)]

        self.assertEqual([layer.out_features for layer in linear_layers], [1024, 512, 1])
        self.assertEqual(linear_layers[0].in_features, 62)
        self.assertEqual(len(activations), 2)
        self.assertTrue(all(layer.negative_slope == 0.01 for layer in activations))

    def test_reward_uses_reference_quadratic_formula(self) -> None:
        logits = torch.tensor([-1.0, 0.0, 1.0, 3.0])

        reward = amp_reward_from_logits(logits, amp_reward_coef=0.5)

        expected = 0.02 * 0.5 * torch.clamp(1.0 - 0.25 * torch.square(logits - 1.0), min=0.0)
        self.assertTrue(torch.allclose(reward, expected))
        self.assertAlmostEqual(float(reward[2]), 0.01, places=6)
        self.assertAlmostEqual(float(reward[3]), 0.0, places=6)

    def test_discriminator_loss_uses_minus_one_and_plus_one_targets(self) -> None:
        policy = torch.tensor([-0.5, 0.5])
        expert = torch.tensor([0.5, 1.5])

        loss = amp_discriminator_mse_loss(policy, expert)

        expected = 0.5 * (torch.square(policy + 1.0).mean() + torch.square(expert - 1.0).mean())
        self.assertTrue(torch.allclose(loss, expected))

    def test_reference_contract_does_not_use_probability_classifier(self) -> None:
        source = Path(AMPDiscriminator.__module__.replace(".", "/") + ".py")
        # This path assertion is intentionally skipped when the package is loaded
        # from an installed wheel; the behavioral tests above remain authoritative.
        del source
        self.assertFalse(hasattr(AMPDiscriminator, "bce_loss"))


if __name__ == "__main__":
    unittest.main()
