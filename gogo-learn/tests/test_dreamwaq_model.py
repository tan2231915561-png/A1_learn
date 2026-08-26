from __future__ import annotations

import unittest
import importlib.util
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    from tensordict import TensorDict
except ModuleNotFoundError:
    torch = None
    TensorDict = None


@unittest.skipIf(torch is None or TensorDict is None, "torch/tensordict are not installed in this Python env")
class DreamWaQModelTest(unittest.TestCase):
    def test_evaluator_privileged_velocity_uses_policy_target_coordinates(self) -> None:
        evaluator = (Path(__file__).resolve().parents[1] / "training/evaluate_dreamwaq_locomotion.py").read_text(
            encoding="utf-8"
        )
        privileged_branch = evaluator.split("elif args.privileged_velocity:", 1)[1].split("else:", 1)[0]

        self.assertIn("policy_nn.get_critic_velocity_target(obs)", privileged_branch)
        self.assertNotIn("robot.data.root_lin_vel_b", privileged_branch)

    def test_ppo_filters_only_known_isaaclab_51_rsl3_compatibility_fields(self) -> None:
        from gogo_learn.dreamwaq.rsl_rl import DreamWaQPPO, PPO

        policy = object()
        with patch.object(PPO, "__init__", return_value=None) as base_init:
            DreamWaQPPO(policy, share_cnn_encoders=False, optimizer="adam", learning_rate=1.0e-3)

        base_init.assert_called_once_with(policy, learning_rate=1.0e-3)
        with self.assertRaises(ValueError):
            DreamWaQPPO(object(), optimizer="sgd")

    def test_model_998_checkpoint_contract(self) -> None:
        from training.validate_a1_pace_dreamwaq import validate_checkpoint

        checkpoint = Path(
            r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\IsaacLab\logs\rsl_rl"
            r"\a1_pace_dreamwaq_midrough_train"
            r"\2026-08-13_18-32-29_a1_pace_dreamwaq_midrough_from_flatstart_b2a0b709_2048e_500it"
            r"\model_998.pt"
        )

        report = validate_checkpoint(checkpoint)

        self.assertEqual(report["sha256"], "e4d829c9b21ed35b662b09b05c74f4551860057a0cfc2cf8a186070df6938b18")
        self.assertEqual(report["iteration"], 998)
        self.assertEqual(report["cenet_shapes"], [[128, 225], [64, 128], [35, 64]])
        self.assertEqual(report["actor_input_shape"], [512, 64])
        self.assertEqual(report["critic_input_shape"], [512, 235])
        self.assertGreater(report["optimizer_state_count"], 0)

    def _make_actor_critic(self, *, noise_std_type: str = "scalar", **kwargs):
        from gogo_learn.dreamwaq.model import DreamWaQActorCritic

        obs = TensorDict(
            {"policy": torch.zeros(2, 225), "critic": torch.zeros(2, 235)},
            batch_size=[2],
        )
        return DreamWaQActorCritic(
            obs=obs,
            obs_groups={"policy": ["policy"], "critic": ["critic"]},
            num_actions=12,
            history_length=5,
            current_obs_dim=45,
            critic_velocity_slice=(45, 48),
            actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
            actor_hidden_dims=[64],
            critic_hidden_dims=[64],
            noise_std_type=noise_std_type,
            **kwargs,
        )

    def test_velocity_target_normalization_uses_running_critic_velocity_statistics(self) -> None:
        actor_critic = self._make_actor_critic(velocity_target_normalization=True)
        critic = torch.zeros(4, 235)
        critic[:, 45:48] = torch.tensor(
            [[1.0, 10.0, -2.0], [2.0, 20.0, -1.0], [3.0, 30.0, 0.0], [4.0, 40.0, 1.0]]
        )
        obs = TensorDict({"policy": torch.zeros(4, 225), "critic": critic}, batch_size=[4])

        actor_critic.update_normalization(obs)
        normalized_target = actor_critic.get_critic_velocity_target(obs)

        self.assertEqual(int(actor_critic.velocity_target_normalizer.count), 4)
        self.assertTrue(torch.allclose(normalized_target.mean(dim=0), torch.zeros(3), atol=1.0e-5))
        self.assertTrue(torch.isfinite(normalized_target).all())

    def test_actor_history_normalization_shares_one_45d_statistic_across_frames(self) -> None:
        actor_critic = self._make_actor_critic(actor_obs_normalization=True)
        history = torch.arange(2 * 5 * 45, dtype=torch.float32).reshape(2, 5, 45)
        obs = TensorDict(
            {"policy": history.reshape(2, 225), "critic": torch.zeros(2, 235)},
            batch_size=[2],
        )

        actor_critic.update_normalization(obs)
        ordered_history = actor_critic.reorder_history(obs["policy"])
        normalized = actor_critic.normalize_actor_history(ordered_history).reshape(2, 5, 45)

        self.assertEqual(tuple(actor_critic.actor_history_normalizer.mean.shape), (45,))
        self.assertEqual(int(actor_critic.actor_history_normalizer.count), 10)
        self.assertTrue(torch.allclose(normalized.reshape(-1, 45).mean(dim=0), torch.zeros(45), atol=1.0e-5))

    def test_online_rms_exporter_matches_policy_inference(self) -> None:
        exporter_path = Path(r"D:\NVIDIA\IsaacLab\source\isaaclab_rl\isaaclab_rl\rsl_rl\exporter.py")
        spec = importlib.util.spec_from_file_location("isaaclab_rsl_exporter_under_test", exporter_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        exporter_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(exporter_module)

        actor_critic = self._make_actor_critic(actor_obs_normalization=True)
        policy_history = torch.randn(8, 225)
        obs = TensorDict(
            {"policy": policy_history, "critic": torch.randn(8, 235)},
            batch_size=[8],
        )
        actor_critic.update_normalization(obs)
        actor_critic.eval()

        expected = actor_critic.act_inference(obs)
        exporter = exporter_module._TorchPolicyExporter(actor_critic, normalizer=actor_critic.actor_obs_normalizer)
        scripted_exporter = torch.jit.script(exporter)
        actual = scripted_exporter(policy_history)

        self.assertTrue(torch.allclose(actual, expected, atol=1.0e-5, rtol=1.0e-5))

    def test_distribution_sanitizes_nonfinite_mean_and_scalar_std(self) -> None:
        actor_critic = self._make_actor_critic()
        mean = torch.tensor([[float("nan"), float("inf"), -float("inf"), 100.0] + [0.0] * 8] * 2)
        actor_critic.std.data[:4] = torch.tensor([float("nan"), float("inf"), -3.0, 0.0])

        actor_critic._update_distribution(mean)

        self.assertTrue(torch.isfinite(actor_critic.distribution.mean).all())
        self.assertTrue((actor_critic.distribution.mean.abs() <= 20.0).all())
        self.assertTrue(torch.isfinite(actor_critic.distribution.stddev).all())
        self.assertTrue((actor_critic.distribution.stddev >= 1.0e-4).all())
        self.assertTrue((actor_critic.distribution.stddev <= 2.0).all())

    def test_distribution_sanitizes_nonfinite_log_std(self) -> None:
        actor_critic = self._make_actor_critic(noise_std_type="log")
        actor_critic.log_std.data[:3] = torch.tensor([float("nan"), float("inf"), -float("inf")])

        actor_critic._update_distribution(torch.zeros(2, 12))

        self.assertTrue(torch.isfinite(actor_critic.distribution.stddev).all())
        self.assertTrue((actor_critic.distribution.stddev >= 1.0e-4).all())
        self.assertTrue((actor_critic.distribution.stddev <= 2.0).all())

    def test_cenet_shapes_and_loss(self) -> None:
        from gogo_learn.dreamwaq.model import ContextAidedEstimator

        batch_size = 4
        obs_dim = 45
        history_length = 5
        cenet = ContextAidedEstimator(obs_dim=obs_dim, history_length=history_length, context_dim=16)
        history = torch.randn(batch_size, history_length * obs_dim)
        target_velocity = torch.randn(batch_size, 3)
        target_next_obs = torch.randn(batch_size, obs_dim)

        output = cenet(history)
        losses = cenet.loss(output, target_velocity, target_next_obs, beta=1.0)

        self.assertEqual(output.velocity.shape, (batch_size, 3))
        self.assertEqual(output.context.shape, (batch_size, 16))
        self.assertEqual(output.reconstructed_next_obs.shape, (batch_size, obs_dim))
        self.assertGreater(float(losses["total"].detach()), 0.0)

    def test_actor_critic_shapes(self) -> None:
        from gogo_learn.dreamwaq.model import DreamWaQActorCritic

        batch_size = 4
        obs = TensorDict(
            {
                "policy": torch.randn(batch_size, 225),
                "critic": torch.randn(batch_size, 235),
            },
            batch_size=[batch_size],
        )
        actor_critic = DreamWaQActorCritic(
            obs=obs,
            obs_groups={"policy": ["policy"], "critic": ["critic"]},
            num_actions=12,
            history_length=5,
            current_obs_dim=45,
            critic_velocity_slice=(45, 48),
            actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
            actor_hidden_dims=[64],
            critic_hidden_dims=[64],
        )

        action = actor_critic.act(obs)
        value = actor_critic.evaluate(obs)
        inference_action = actor_critic.act_inference(obs)
        target_velocity = actor_critic.get_critic_velocity_target(obs)
        losses = actor_critic.cenet_loss(obs, target_velocity)

        self.assertEqual(action.shape, (batch_size, 12))
        self.assertEqual(inference_action.shape, (batch_size, 12))
        self.assertEqual(value.shape, (batch_size, 1))
        self.assertEqual(target_velocity.shape, (batch_size, 3))
        self.assertIn("estimation", losses)

    def test_term_major_history_reorders_to_frame_major(self) -> None:
        from gogo_learn.dreamwaq.model import DreamWaQActorCritic

        batch_size = 2
        history_length = 5
        term_dims = [3, 3, 3, 12, 12, 12]
        obs_dim = sum(term_dims)
        term_major_terms = []
        latest_terms = []
        for term_index, term_dim in enumerate(term_dims):
            values = torch.full((batch_size, history_length, term_dim), float(term_index))
            values[:, -1, :] = 100.0 + term_index
            term_major_terms.append(values.reshape(batch_size, history_length * term_dim))
            latest_terms.append(values[:, -1, :])
        term_major_history = torch.cat(term_major_terms, dim=1)
        expected_current = torch.cat(latest_terms, dim=1)
        obs = TensorDict(
            {
                "policy": term_major_history,
                "critic": torch.randn(batch_size, 235),
            },
            batch_size=[batch_size],
        )
        actor_critic = DreamWaQActorCritic(
            obs=obs,
            obs_groups={"policy": ["policy"], "critic": ["critic"]},
            num_actions=12,
            history_length=history_length,
            current_obs_dim=obs_dim,
            critic_velocity_slice=(45, 48),
            actor_obs_term_dims=term_dims,
            actor_hidden_dims=[64],
            critic_hidden_dims=[64],
        )

        reordered = actor_critic.reorder_history(term_major_history)
        current = actor_critic.get_current_actor_obs(obs, reordered)

        self.assertTrue(torch.equal(current, expected_current))

    def test_adaboot_probability_decreases_with_reward_cv(self) -> None:
        from gogo_learn.dreamwaq.model import adaboot_probability

        stable_rewards = torch.tensor([10.0, 10.2, 9.8, 10.1])
        noisy_rewards = torch.tensor([1.0, 20.0, -4.0, 15.0])
        self.assertGreater(float(adaboot_probability(stable_rewards)), float(adaboot_probability(noisy_rewards)))

    def test_actor_mean_is_deterministic_for_same_observation(self) -> None:
        from gogo_learn.dreamwaq.model import DreamWaQActorCritic

        batch_size = 4
        obs = TensorDict(
            {
                "policy": torch.randn(batch_size, 225),
                "critic": torch.randn(batch_size, 235),
            },
            batch_size=[batch_size],
        )
        actor_critic = DreamWaQActorCritic(
            obs=obs,
            obs_groups={"policy": ["policy"], "critic": ["critic"]},
            num_actions=12,
            history_length=5,
            current_obs_dim=45,
            critic_velocity_slice=(45, 48),
            actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
            actor_hidden_dims=[64],
            critic_hidden_dims=[64],
        )

        first = actor_critic.compute_action_mean(obs, deterministic_cenet=False)
        second = actor_critic.compute_action_mean(obs, deterministic_cenet=False)

        self.assertTrue(torch.equal(first, second))

    def test_public_cenet_mode_samples_velocity_and_latent(self) -> None:
        from gogo_learn.dreamwaq.model import DreamWaQActorCritic

        batch_size = 4
        obs = TensorDict(
            {
                "policy": torch.randn(batch_size, 225),
                "critic": torch.randn(batch_size, 235),
            },
            batch_size=[batch_size],
        )
        actor_critic = DreamWaQActorCritic(
            obs=obs,
            obs_groups={"policy": ["policy"], "critic": ["critic"]},
            num_actions=12,
            history_length=5,
            current_obs_dim=45,
            critic_velocity_slice=(45, 48),
            actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
            actor_hidden_dims=[64],
            critic_hidden_dims=[64],
            actor_cenet_mode="sample",
            cenet_sample_velocity=True,
        )

        first = actor_critic.compute_action_mean(obs, deterministic_cenet=False)
        first_output = actor_critic._last_cenet_output
        second = actor_critic.compute_action_mean(obs, deterministic_cenet=False)
        second_output = actor_critic._last_cenet_output

        self.assertIsNotNone(first_output)
        self.assertIsNotNone(second_output)
        self.assertEqual(first_output.velocity_logvar.shape, (batch_size, 3))
        self.assertFalse(torch.equal(first, second))
        self.assertFalse(torch.equal(first_output.velocity, second_output.velocity))

    def test_rollout_storage_preserves_adaboot_mask(self) -> None:
        from gogo_learn.dreamwaq.storage import DreamWaQRolloutStorage

        num_envs = 3
        env_ids = torch.arange(num_envs, dtype=torch.float32).unsqueeze(-1)
        obs = TensorDict({"policy": env_ids.repeat(1, 4)}, batch_size=[num_envs])
        storage = DreamWaQRolloutStorage("rl", num_envs, 1, obs, actions_shape=(2,), device="cpu")
        transition = DreamWaQRolloutStorage.Transition()
        transition.observations = obs
        transition.next_observations = obs.clone()
        transition.actions = torch.randn(num_envs, 2)
        transition.rewards = torch.zeros(num_envs)
        transition.dones = torch.zeros(num_envs, dtype=torch.bool)
        transition.values = torch.zeros(num_envs, 1)
        transition.actions_log_prob = torch.zeros(num_envs)
        transition.action_mean = torch.zeros(num_envs, 2)
        transition.action_sigma = torch.ones(num_envs, 2)
        expected_mask = torch.tensor([[True], [False], [True]])
        transition.adaboot_use_estimator_mask = expected_mask

        storage.add_transitions(transition)
        storage.compute_returns(torch.zeros(num_envs, 1), gamma=0.99, lam=0.95)
        batch = next(storage.mini_batch_generator(num_mini_batches=1, num_epochs=1))

        env_order = batch[0]["policy"][:, 0].to(torch.long)
        self.assertTrue(torch.equal(batch[10], expected_mask[env_order]))

    def test_next_observation_mask_excludes_done_transitions(self) -> None:
        from gogo_learn.dreamwaq.storage import DreamWaQRolloutStorage

        num_envs = 3
        env_ids = torch.arange(num_envs, dtype=torch.float32).unsqueeze(-1)
        obs = TensorDict({"policy": env_ids.repeat(1, 4)}, batch_size=[num_envs])
        storage = DreamWaQRolloutStorage("rl", num_envs, 1, obs, actions_shape=(2,), device="cpu")
        transition = DreamWaQRolloutStorage.Transition()
        transition.observations = obs
        transition.next_observations = obs.clone()
        transition.actions = torch.randn(num_envs, 2)
        transition.rewards = torch.zeros(num_envs)
        transition.dones = torch.tensor([False, True, False])
        transition.values = torch.zeros(num_envs, 1)
        transition.actions_log_prob = torch.zeros(num_envs)
        transition.action_mean = torch.zeros(num_envs, 2)
        transition.action_sigma = torch.ones(num_envs, 2)

        storage.add_transitions(transition)
        storage.compute_returns(torch.zeros(num_envs, 1), gamma=0.99, lam=0.95)
        batch = next(storage.mini_batch_generator(num_mini_batches=1, num_epochs=1))

        env_order = batch[0]["policy"][:, 0].to(torch.long)
        expected_mask = torch.tensor([[True], [False], [True]])
        self.assertTrue(torch.equal(batch[9], expected_mask[env_order]))


if __name__ == "__main__":
    unittest.main()
