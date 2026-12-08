from __future__ import annotations

import unittest

import torch
from tensordict import TensorDict

from gogo_learn.dreamwaq.model import DreamWaQActorCritic


class CENetCleanTargetTest(unittest.TestCase):
    def make_policy(self, *, normalize=False, obs=None):
        if obs is None:
            obs = TensorDict(
                {"policy": torch.full((2, 12), 2.0), "critic": torch.zeros(2, 3),
                 "cenet_target": torch.full((2, 2), 3.0)}, batch_size=[2],
            )
        policy = DreamWaQActorCritic(
            obs, {"policy": ["policy"], "critic": ["critic"]}, 2,
            history_length=5, history_includes_current=True, current_obs_dim=2,
            actor_obs_term_dims=[2], critic_velocity_slice=(0, 3),
            reconstruction_target_group="cenet_target", actor_obs_normalization=normalize,
            actor_hidden_dims=[4], critic_hidden_dims=[4],
        )
        with torch.no_grad():
            for parameter in policy.cenet.parameters():
                parameter.zero_()
        return policy, obs

    def test_current_reconstruction_uses_clean_target_instead_of_noisy_policy(self):
        policy, obs = self.make_policy()
        loss = policy.cenet_loss(obs, torch.zeros(2, 3))["reconstruction"]
        self.assertAlmostEqual(float(loss), 9.0, places=5)
        obs["policy"][:, -2:] = 20.0
        changed_loss = policy.cenet_loss(obs, torch.zeros(2, 3))["reconstruction"]
        torch.testing.assert_close(changed_loss, loss)

    def test_clean_target_uses_the_shared_actor_normalizer(self):
        policy, obs = self.make_policy(normalize=True)
        policy.actor_history_normalizer.update(torch.tensor([[-1.0, -1.0], [3.0, 3.0]]))
        expected = policy.actor_history_normalizer(obs["cenet_target"]).square().mean()
        loss = policy.cenet_loss(obs, torch.zeros(2, 3))["reconstruction"]
        torch.testing.assert_close(loss, expected)
        self.assertEqual(int(policy.actor_history_normalizer.count), 2)

    def test_next_reconstruction_uses_next_clean_target(self):
        policy, obs = self.make_policy()
        next_obs = obs.clone()
        next_obs["cenet_target"][:] = 4.0
        loss = policy.cenet_loss(obs, torch.zeros(2, 3), next_obs=next_obs)["reconstruction"]
        self.assertAlmostEqual(float(loss), 16.0, places=5)

    def test_missing_clean_target_is_rejected(self):
        obs = TensorDict({"policy": torch.zeros(2, 12), "critic": torch.zeros(2, 3)}, batch_size=[2])
        with self.assertRaisesRegex(ValueError, "reconstruction.*group"):
            self.make_policy(obs=obs)

    def test_wrong_clean_target_width_is_rejected(self):
        obs = TensorDict(
            {"policy": torch.zeros(2, 12), "critic": torch.zeros(2, 3),
             "cenet_target": torch.zeros(2, 3)}, batch_size=[2],
        )
        with self.assertRaisesRegex(ValueError, "reconstruction.*dim"):
            self.make_policy(obs=obs)

    def test_clean_target_training_still_has_finite_cenet_gradients(self):
        policy, obs = self.make_policy()
        policy.cenet_loss(obs, torch.zeros(2, 3))["total"].backward()
        gradients = [parameter.grad for parameter in policy.cenet.parameters() if parameter.grad is not None]
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients), 0.0)


if __name__ == "__main__":
    unittest.main()
