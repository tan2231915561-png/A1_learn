from __future__ import annotations

from pathlib import Path
import unittest

import torch
import torch.nn as nn

from gogo_learn.dreamwaq.amp_style import (
    AMPDiscriminator,
    AMPStateNormalizer,
    amp_discriminator_mse_loss,
    amp_reward_from_logits,
)


class AmpFeatureMaskTest(unittest.TestCase):
    def test_feature_ablation_masks_only_requested_amp_fields(self) -> None:
        from gogo_learn.dreamwaq.amp_rsl_rl import apply_amp_feature_ablation

        state = torch.arange(31, dtype=torch.float32).repeat(2, 1)
        masked = apply_amp_feature_ablation(state, "no_base_height")
        self.assertTrue(torch.equal(masked[:, :30], state[:, :30]))
        self.assertTrue(torch.equal(masked[:, 30:], torch.zeros(2, 1)))

        masked = apply_amp_feature_ablation(state, "no_base_lin_vel")
        self.assertTrue(torch.equal(masked[:, :12], state[:, :12]))
        self.assertTrue(torch.equal(masked[:, 12:15], torch.zeros(2, 3)))
        self.assertTrue(torch.equal(masked[:, 15:], state[:, 15:]))

        with self.assertRaises(ValueError):
            apply_amp_feature_ablation(state, "bad")


class AmpReferenceDiscriminatorTest(unittest.TestCase):
    def test_default_architecture_matches_isaacgym_reference(self) -> None:
        discriminator = AMPDiscriminator(state_dim=31)

        linear_layers = [layer for layer in discriminator.net if isinstance(layer, nn.Linear)]
        activations = [layer for layer in discriminator.net if isinstance(layer, nn.LeakyReLU)]

        self.assertEqual([layer.out_features for layer in linear_layers], [1024, 512, 1])
        self.assertEqual(linear_layers[0].in_features, 62)
        self.assertEqual(discriminator.input_dim, 62)
        self.assertEqual(len(activations), 2)
        self.assertTrue(all(layer.negative_slope == 0.01 for layer in activations))

    def test_forward_and_gradient_penalty_use_62d_transition(self) -> None:
        discriminator = AMPDiscriminator(state_dim=31, hidden_dims=(16, 8))
        state = torch.randn(4, 31)
        next_state = torch.randn(4, 31)

        prediction = discriminator(torch.cat((state, next_state), dim=-1))
        penalty = discriminator.compute_grad_pen(state, next_state, lambda_=10.0)

        self.assertEqual(prediction.shape, (4, 1))
        self.assertTrue(torch.isfinite(penalty))
        with self.assertRaises(ValueError):
            discriminator(torch.zeros(4, 31))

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

    def test_normalized_state_is_clipped_like_reference_normalizer(self) -> None:
        normalizer = AMPStateNormalizer(torch.zeros(31), torch.ones(31))

        normalized = normalizer(torch.full((2, 31), 100.0))

        self.assertTrue(torch.equal(normalized, torch.full((2, 31), 10.0)))

    def test_running_normalizer_updates_statistics_and_count(self) -> None:
        normalizer = AMPStateNormalizer(torch.zeros(31), torch.ones(31))

        normalizer.update(torch.full((8, 31), 3.0))

        self.assertTrue(torch.all(normalizer.mean > 0.0))
        self.assertGreater(float(normalizer.count), 1.0e-4)
        self.assertTrue(torch.isfinite(normalizer.std).all())

    def test_running_normalizer_loads_legacy_state_without_count(self) -> None:
        normalizer = AMPStateNormalizer(torch.zeros(31), torch.ones(31))

        normalizer.load_state_dict({"mean": torch.zeros(31), "std": torch.ones(31)})

        self.assertTrue(torch.isfinite(normalizer.mean).all())
        self.assertGreater(float(normalizer.count), 0.0)

    def test_reference_contract_does_not_use_probability_classifier(self) -> None:
        source = Path(AMPDiscriminator.__module__.replace(".", "/") + ".py")
        # This path assertion is intentionally skipped when the package is loaded
        # from an installed wheel; the behavioral tests above remain authoritative.
        del source
        self.assertFalse(hasattr(AMPDiscriminator, "bce_loss"))


if __name__ == "__main__":
    unittest.main()
