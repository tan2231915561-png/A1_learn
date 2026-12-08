from __future__ import annotations

import unittest
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    from tensordict import TensorDict
except ModuleNotFoundError:
    torch = None
    TensorDict = None


@unittest.skipIf(torch is None or TensorDict is None, "torch/tensordict are not installed in this Python env")
class DreamWaQModelTest(unittest.TestCase):
    @staticmethod
    def _module_grad_norm(module) -> float:
        return float(
            sum(
                parameter.grad.detach().abs().sum().item()
                for parameter in module.parameters()
                if parameter.grad is not None
            )
        )

    @staticmethod
    def _make_runner_with_terrain(num_envs: int = 16):
        from gogo_learn.dreamwaq.runner import DreamWaQOnPolicyRunner

        policy = torch.nn.Linear(3, 1)
        cenet = torch.nn.Linear(3, 2)
        alg = SimpleNamespace(
            policy=policy,
            optimizer=torch.optim.Adam(policy.parameters(), lr=1.0e-3),
            cenet_optimizer=torch.optim.Adam(cenet.parameters(), lr=1.0e-3),
        )
        terrain_origins = torch.arange(10 * 2 * 3, dtype=torch.float32).reshape(10, 2, 3)
        terrain_levels = torch.arange(num_envs, dtype=torch.long) % 5
        terrain_types = torch.arange(num_envs, dtype=torch.long) % 2
        terrain = SimpleNamespace(
            terrain_levels=terrain_levels.clone(),
            terrain_types=terrain_types.clone(),
            terrain_origins=terrain_origins,
            env_origins=terrain_origins[terrain_levels, terrain_types].clone(),
            max_terrain_level=10,
        )
        base_env = SimpleNamespace(
            scene=SimpleNamespace(terrain=terrain),
            _gogo_public_like_terrain_curriculum_started=True,
        )
        reset_state = {"count": 0}

        def reset():
            reset_state["count"] += 1
            base_env._gogo_public_like_terrain_curriculum_started = True

        runner = DreamWaQOnPolicyRunner.__new__(DreamWaQOnPolicyRunner)
        runner.alg = alg
        runner.env = SimpleNamespace(unwrapped=base_env, reset=reset)
        runner.current_learning_iteration = 7
        runner.logger_type = "tensorboard"
        runner.disable_logs = True
        runner.writer = None
        return runner, terrain, reset_state

    def test_coupled_actor_loss_reaches_cenet(self) -> None:
        torch.manual_seed(23)
        actor_critic = self._make_actor_critic(detach_cenet_for_actor=False)
        obs = TensorDict(
            {"policy": torch.randn(4, 225), "critic": torch.randn(4, 235)},
            batch_size=[4],
        )

        actor_critic.act_inference(obs).square().mean().backward()

        self.assertGreater(self._module_grad_norm(actor_critic.cenet), 0.0)

    def test_detached_actor_loss_does_not_reach_cenet(self) -> None:
        torch.manual_seed(23)
        actor_critic = self._make_actor_critic(detach_cenet_for_actor=True)
        obs = TensorDict(
            {"policy": torch.randn(4, 225), "critic": torch.randn(4, 235)},
            batch_size=[4],
        )

        actor_critic.act_inference(obs).square().mean().backward()

        self.assertEqual(self._module_grad_norm(actor_critic.cenet), 0.0)
        self.assertGreater(self._module_grad_norm(actor_critic._actor_core), 0.0)

    def test_detached_mode_cenet_loss_still_trains_cenet(self) -> None:
        torch.manual_seed(29)
        actor_critic = self._make_actor_critic(detach_cenet_for_actor=True)
        obs = TensorDict(
            {"policy": torch.randn(4, 225), "critic": torch.randn(4, 235)},
            batch_size=[4],
        )

        target_velocity = actor_critic.get_critic_velocity_target(obs)
        actor_critic.cenet_loss(obs, target_velocity)["total"].backward()

        grad_norm = self._module_grad_norm(actor_critic.cenet)
        self.assertGreater(grad_norm, 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(grad_norm)))

    def test_sample_mode_inference_is_deterministic(self) -> None:
        torch.manual_seed(29)
        actor_critic = self._make_actor_critic(actor_cenet_mode="sample")
        actor_critic.eval()
        obs = TensorDict(
            {"policy": torch.randn(4, 225), "critic": torch.randn(4, 235)},
            batch_size=[4],
        )

        first = actor_critic.act_inference(obs)
        second = actor_critic.act_inference(obs)

        torch.testing.assert_close(first, second)

    def test_cenet_log_variances_are_bounded_before_sampling(self) -> None:
        from gogo_learn.dreamwaq.model import ContextAidedEstimator

        torch.manual_seed(31)
        cenet = ContextAidedEstimator(
            obs_dim=45,
            history_length=5,
            velocity_dim=3,
            context_dim=16,
            sample_velocity=True,
        )
        with torch.no_grad():
            cenet.encoder[-1].bias.fill_(100.0)

        output = cenet(torch.zeros(4, 225), torch.zeros(4, 45), force_sample=True)

        self.assertLessEqual(float(output.velocity_logvar.abs().max()), 5.0)
        self.assertLessEqual(float(output.latent_logvar.abs().max()), 5.0)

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

    def test_unchanged_gaussian_keeps_ppo_learning_rate(self) -> None:
        from gogo_learn.dreamwaq.rsl_rl import DreamWaQPPO

        alg = DreamWaQPPO(self._make_actor_critic(), device="cpu", desired_kl=0.01, learning_rate=1.0e-3)
        std = torch.full((8, 12), 0.025)
        mean = torch.zeros_like(std)

        alg._adapt_learning_rate(std, std, mean, mean)
        self.assertEqual(alg.learning_rate, 1.0e-3)
        alg._adapt_learning_rate(std, std, mean, mean + 0.01)
        self.assertLess(alg.learning_rate, 1.0e-3)

    def test_adaptive_learning_rate_respects_configured_bounds(self) -> None:
        from gogo_learn.dreamwaq.rsl_rl import DreamWaQPPO

        alg = DreamWaQPPO(
            self._make_actor_critic(), device="cpu", desired_kl=0.01, learning_rate=1e-5,
            min_learning_rate=3e-6, max_learning_rate=3e-5,
        )
        std = torch.full((4, 12), 0.025)
        mean = torch.zeros_like(std)
        for _ in range(20):
            alg._adapt_learning_rate(std, std, mean, mean + 0.0005)
        self.assertEqual(alg.learning_rate, 3e-5)
        for _ in range(20):
            alg._adapt_learning_rate(std, std, mean, mean + 0.02)
        self.assertEqual(alg.learning_rate, 3e-6)
        self.assertEqual(alg.optimizer.param_groups[0]["lr"], 3e-6)

    def test_critic_warmup_updates_only_value_network(self) -> None:
        from gogo_learn.dreamwaq.rsl_rl import DreamWaQPPO

        policy = self._make_actor_critic()
        alg = DreamWaQPPO(policy, device="cpu", adaboot=False, num_mini_batches=1, num_learning_epochs=1)
        obs = TensorDict({"policy": torch.zeros(2, 225), "critic": torch.ones(2, 235)}, batch_size=[2])
        alg.init_storage("rl", 2, 4, obs, [12])
        before = {name: tensor.clone() for name, tensor in policy.state_dict().items()}
        with torch.inference_mode():
            for _ in range(4):
                alg.act(obs)
                alg.process_env_step(obs, torch.ones(2), torch.zeros(2, dtype=torch.bool), {})
            alg.compute_returns(obs)

        self.assertGreater(alg.update_critic(), 0.0)
        after = policy.state_dict()
        changed = [name for name in before if not torch.equal(before[name], after[name])]
        self.assertTrue(changed)
        self.assertTrue(all(name.startswith("critic.") for name in changed))
        self.assertEqual(alg.storage.step, 0)
        self.assertFalse(alg.cenet_optimizer.state)

    def test_runner_warms_critic_once_before_ppo(self) -> None:
        from gogo_learn.dreamwaq.runner import DreamWaQOnPolicyRunner, OnPolicyRunner

        runner = DreamWaQOnPolicyRunner.__new__(DreamWaQOnPolicyRunner)
        runner.cfg = {"critic_warmup_rollouts": 8, "critic_warmup_steps_per_env": 128}
        runner.schedule_critic_warmup()

        with patch.object(runner, "_warmup_critic") as warmup, patch.object(OnPolicyRunner, "learn") as learn:
            runner.learn(3, init_at_random_ep_len=True)
            runner.learn(2)

        warmup.assert_called_once_with(8, 128)
        self.assertEqual([entry.args for entry in learn.call_args_list], [(3, False), (2, False)])

    def test_dreamwaq_runner_round_trips_cenet_optimizer_state(self) -> None:
        from gogo_learn.dreamwaq.runner import DreamWaQOnPolicyRunner

        policy = torch.nn.Linear(3, 1)
        cenet = torch.nn.Linear(3, 2)
        alg = SimpleNamespace(
            policy=policy,
            optimizer=torch.optim.Adam(policy.parameters(), lr=1.0e-3),
            cenet_optimizer=torch.optim.Adam(cenet.parameters(), lr=1.0e-3),
        )
        runner = DreamWaQOnPolicyRunner.__new__(DreamWaQOnPolicyRunner)
        runner.alg = alg
        runner.current_learning_iteration = 7
        runner.logger_type = "tensorboard"
        runner.disable_logs = True
        runner.writer = None

        loss = cenet(torch.ones(4, 3)).square().mean()
        loss.backward()
        alg.cenet_optimizer.step()
        expected_state = alg.cenet_optimizer.state_dict()
        path = Path(self.id())
        try:
            runner.save(str(path))
            saved = torch.load(path, map_location="cpu", weights_only=False)
            self.assertIn("cenet_optimizer_state_dict", saved)

            for parameter in cenet.parameters():
                parameter.data.zero_()
            alg.cenet_optimizer = torch.optim.Adam(cenet.parameters(), lr=1.0e-3)
            runner.alg.cenet_optimizer = alg.cenet_optimizer
            runner.load(str(path), load_optimizer=True, map_location="cpu")

            actual_state = runner.alg.cenet_optimizer.state_dict()
            self.assertEqual(actual_state["state"].keys(), expected_state["state"].keys())
            for key in expected_state["state"]:
                for name, value in expected_state["state"][key].items():
                    self.assertTrue(torch.equal(value, actual_state["state"][key][name]))
        finally:
            path.unlink(missing_ok=True)

    def test_dreamwaq_runner_round_trips_terrain_curriculum_state(self) -> None:
        runner, terrain, reset_state = self._make_runner_with_terrain()
        expected_levels = terrain.terrain_levels.clone()
        expected_types = terrain.terrain_types.clone()
        path = Path(f"{self.id()}.pt")
        try:
            runner.save(str(path))
            saved = torch.load(path, map_location="cpu", weights_only=False)
            self.assertIn("terrain_curriculum_state", saved)

            terrain.terrain_levels.zero_()
            terrain.terrain_types.zero_()
            terrain.env_origins.zero_()
            runner.load(str(path), load_optimizer=True, map_location="cpu")

            self.assertTrue(torch.equal(terrain.terrain_levels, expected_levels))
            self.assertTrue(torch.equal(terrain.terrain_types, expected_types))
            self.assertTrue(
                torch.equal(
                    terrain.env_origins,
                    terrain.terrain_origins[expected_levels, expected_types],
                )
            )
            self.assertEqual(reset_state["count"], 1)
        finally:
            path.unlink(missing_ok=True)

    def test_dreamwaq_runner_migrates_legacy_checkpoint_from_requested_mean_level(self) -> None:
        runner, terrain, reset_state = self._make_runner_with_terrain(num_envs=100)
        path = Path(f"{self.id()}.pt")
        try:
            runner.save(str(path))
            legacy = torch.load(path, map_location="cpu", weights_only=False)
            legacy.pop("terrain_curriculum_state", None)
            torch.save(legacy, path)
            terrain.terrain_levels.zero_()
            terrain.env_origins.zero_()

            with patch.dict("os.environ", {"GOGO_TERRAIN_CURRICULUM_RESUME_MEAN": "2.570699"}, clear=False):
                runner.load(str(path), load_optimizer=True, map_location="cpu")

            self.assertAlmostEqual(float(terrain.terrain_levels.float().mean()), 2.570699, delta=0.01)
            self.assertGreaterEqual(int(terrain.terrain_levels.min()), 0)
            self.assertLess(int(terrain.terrain_levels.max()), terrain.max_terrain_level)
            self.assertTrue(
                torch.equal(
                    terrain.env_origins,
                    terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types],
                )
            )
            self.assertEqual(reset_state["count"], 1)
        finally:
            path.unlink(missing_ok=True)

    def test_dreamwaq_resume_does_not_randomize_initial_episode_lengths(self) -> None:
        from gogo_learn.dreamwaq.runner import DreamWaQOnPolicyRunner, OnPolicyRunner

        runner = DreamWaQOnPolicyRunner.__new__(DreamWaQOnPolicyRunner)
        runner._resumed_from_checkpoint = True

        with patch.object(OnPolicyRunner, "learn", return_value=None) as base_learn:
            runner.learn(num_learning_iterations=10, init_at_random_ep_len=True)

        base_learn.assert_called_once_with(10, False)

    def test_dreamwaq_fresh_training_keeps_randomized_initial_episode_lengths(self) -> None:
        from gogo_learn.dreamwaq.runner import DreamWaQOnPolicyRunner, OnPolicyRunner

        runner = DreamWaQOnPolicyRunner.__new__(DreamWaQOnPolicyRunner)
        runner._resumed_from_checkpoint = False

        with patch.object(OnPolicyRunner, "learn", return_value=None) as base_learn:
            runner.learn(num_learning_iterations=10, init_at_random_ep_len=True)

        base_learn.assert_called_once_with(10, True)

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

    def test_raw_cenet_velocity_inverts_online_normalization(self) -> None:
        actor_critic = self._make_actor_critic(velocity_target_normalization=True)
        raw_velocity = torch.tensor(
            [[-0.4, 0.1, -0.2], [0.0, -0.1, 0.0], [0.4, 0.2, 0.2], [0.8, -0.2, 0.4]]
        )
        actor_critic.velocity_target_normalizer.update(raw_velocity)
        normalized_velocity = actor_critic.velocity_target_normalizer(raw_velocity)

        recovered = actor_critic.get_raw_cenet_velocity(normalized_velocity)

        self.assertTrue(torch.allclose(recovered, raw_velocity, atol=1.0e-6, rtol=1.0e-6))

    def test_raw_cenet_velocity_is_identity_without_normalization(self) -> None:
        actor_critic = self._make_actor_critic(velocity_target_normalization=False)
        velocity = torch.randn(4, 3)

        self.assertTrue(torch.equal(actor_critic.get_raw_cenet_velocity(velocity), velocity))

    def test_velocity_target_group_is_used_without_critic_scaling(self) -> None:
        from gogo_learn.dreamwaq.model import DreamWaQActorCritic

        target = torch.tensor([[0.3, -0.2, 0.1], [-0.4, 0.5, -0.6]])
        critic = torch.randn(2, 235)
        critic[:, 45:48] = 2.0 * target
        obs = TensorDict(
            {
                "policy": torch.randn(2, 225),
                "critic": critic,
                "velocity_target": target,
            },
            batch_size=[2],
        )
        actor_critic = DreamWaQActorCritic(
            obs=obs,
            obs_groups={"policy": ["policy"], "critic": ["critic"]},
            num_actions=12,
            history_length=5,
            current_obs_dim=45,
            velocity_target_group="velocity_target",
            critic_velocity_slice=None,
            actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
            actor_hidden_dims=[64],
            critic_hidden_dims=[64],
        )

        self.assertTrue(torch.equal(actor_critic.get_raw_critic_velocity_target(obs), target))

    def test_public_foot_clearance_uses_body_frame_height_and_lateral_speed(self) -> None:
        from types import SimpleNamespace
        from isaaclab.managers import SceneEntityCfg
        from isaaclab_ext.a1_locomotion import mdp as gogo_mdp

        asset = SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=torch.zeros(1, 3),
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                body_pos_w=torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
                body_lin_vel_w=torch.tensor([[[0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]]),
            )
        )
        asset.data.body_pos_w[0, 0, 2] = -0.20
        asset.data.body_pos_w[0, 1, 2] = -0.10
        env = SimpleNamespace(scene={"robot": asset}, device="cpu")
        cfg = SceneEntityCfg("robot", body_ids=[0, 1])

        value = gogo_mdp.dreamwaq_foot_clearance_body_frame(env, cfg, desired_clearance=-0.20)

        self.assertTrue(torch.allclose(value, torch.tensor([0.0])))

    def test_stumble_penalty_detects_horizontal_foot_impact(self) -> None:
        from types import SimpleNamespace
        from isaaclab.managers import SceneEntityCfg
        from gogo_learn.dreamwaq.model import DreamWaQActorCritic  # noqa: F401
        from isaaclab_ext.a1_locomotion import mdp as gogo_mdp

        sensor = SimpleNamespace(
            data=SimpleNamespace(
                net_forces_w=torch.tensor([[[0.0, 0.0, 10.0], [6.0, 0.0, 0.5]]]),
            )
        )
        env = SimpleNamespace(scene=SimpleNamespace(sensors={"contact_forces": sensor}))
        cfg = SceneEntityCfg("contact_forces", body_ids=[0, 1])

        value = gogo_mdp.stumble_penalty(env, cfg, threshold_ratio=5.0)

        self.assertTrue(torch.equal(value, torch.tensor([1.0])))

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

    def test_distribution_rejects_nonfinite_mean(self) -> None:
        actor_critic = self._make_actor_critic()
        mean = torch.tensor([[float("nan"), float("inf"), -float("inf"), 100.0] + [0.0] * 8] * 2)

        with self.assertRaisesRegex(FloatingPointError, "action mean"):
            actor_critic._update_distribution(mean)

    def test_distribution_rejects_nonfinite_log_std(self) -> None:
        actor_critic = self._make_actor_critic(noise_std_type="log")
        actor_critic.log_std.data[:3] = torch.tensor([float("nan"), float("inf"), -float("inf")])

        with self.assertRaisesRegex(FloatingPointError, "action log_std"):
            actor_critic._update_distribution(torch.zeros(2, 12))

    def test_distribution_rejects_nonfinite_scalar_std(self) -> None:
        actor_critic = self._make_actor_critic()
        actor_critic.std.data[0] = float("nan")

        with self.assertRaisesRegex(FloatingPointError, "action std"):
            actor_critic._update_distribution(torch.zeros(2, 12))

    def test_distribution_projects_raw_scalar_std_to_safe_range(self) -> None:
        actor_critic = self._make_actor_critic(min_action_std=0.10, max_action_std=2.0)
        actor_critic.std.data[:4] = torch.tensor([-1.0, 0.0, 0.05, 3.0])

        actor_critic._update_distribution(torch.zeros(2, 12))

        self.assertTrue(torch.isfinite(actor_critic.distribution.stddev).all())
        self.assertTrue((actor_critic.std >= 0.10).all())
        self.assertTrue((actor_critic.std <= 2.0).all())
        self.assertTrue((actor_critic.distribution.stddev >= 0.10).all())
        self.assertTrue((actor_critic.distribution.stddev <= 2.0).all())

    def test_ppo_update_separates_losses_clipping_and_std_projection(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "gogo_learn/dreamwaq/rsl_rl.py").read_text(
            encoding="utf-8"
        )

        self.assertNotIn("policy_loss = loss - weighted_cenet_loss", source)
        self.assertNotIn("clip_grad_norm_(self.policy.parameters()", source)
        self.assertIn("clip_grad_norm_(self._rl_parameters", source)
        self.assertIn("self.policy.project_action_std_()", source)
        self.assertIn("_require_finite_tensor", source)

    def test_adaptive_learning_rate_clamps_to_one_e_minus_five(self) -> None:
        from gogo_learn.dreamwaq.rsl_rl import DreamWaQPPO

        alg = DreamWaQPPO(self._make_actor_critic(), device="cpu", desired_kl=0.01, learning_rate=1.0e-5)
        std = torch.full((4, 12), 0.025)
        mean = torch.zeros_like(std)
        alg._adapt_learning_rate(std, std, mean, mean + 0.02)
        self.assertEqual(alg.learning_rate, 1.0e-5)
        self.assertEqual(alg.max_learning_rate, 1.0e-2)

    def test_ppo_nonfinite_report_names_bad_intermediate_tensors(self) -> None:
        from gogo_learn.dreamwaq.rsl_rl import DreamWaQPPO

        report = DreamWaQPPO._nonfinite_component_report(
            {
                "advantages": torch.tensor([0.0, float("nan")]),
                "ratio": torch.tensor([float("inf"), 1.0]),
                "value_loss": torch.tensor([0.0, 1.0]),
            }
        )

        self.assertIn("advantages", report)
        self.assertIn("ratio", report)
        self.assertIn("bad=1", report)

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

    def test_cenet_kl_sums_latent_dimensions_before_batch_mean(self) -> None:
        from gogo_learn.dreamwaq.model import CENetOutput, ContextAidedEstimator

        batch_size = 3
        context_dim = 16
        cenet = ContextAidedEstimator(obs_dim=45, history_length=5, context_dim=context_dim)
        zeros_obs = torch.zeros(batch_size, 45)
        zeros_vel = torch.zeros(batch_size, 3)
        output = CENetOutput(
            velocity=zeros_vel,
            context=torch.zeros(batch_size, context_dim),
            reconstructed_next_obs=zeros_obs,
            latent_mu=torch.ones(batch_size, context_dim),
            latent_logvar=torch.zeros(batch_size, context_dim),
            velocity_mu=zeros_vel,
            velocity_logvar=zeros_vel,
        )

        losses = cenet.loss(output, zeros_vel, zeros_obs, beta=1.0)

        self.assertAlmostEqual(float(losses["kl"]), 0.5 * context_dim, places=6)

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

    def test_reference_history_excludes_current_frame_from_cenet(self) -> None:
        from gogo_learn.dreamwaq.model import DreamWaQActorCritic

        batch_size = 2
        history_length = 5
        source_history_length = history_length + 1
        term_dims = [3, 3, 3, 12, 12, 12]
        obs_dim = sum(term_dims)
        term_major_terms = []
        expected_frames = []
        for term_index, term_dim in enumerate(term_dims):
            values = torch.empty(batch_size, source_history_length, term_dim)
            for frame in range(source_history_length):
                values[:, frame, :] = 100.0 * frame + term_index
            term_major_terms.append(values.reshape(batch_size, source_history_length * term_dim))
            expected_frames.append(values)
        term_major_history = torch.cat(term_major_terms, dim=1)
        expected_ordered = torch.cat(expected_frames, dim=-1)
        obs = TensorDict(
            {"policy": term_major_history, "critic": torch.randn(batch_size, 235)},
            batch_size=[batch_size],
        )
        actor_critic = DreamWaQActorCritic(
            obs=obs,
            obs_groups={"policy": ["policy"], "critic": ["critic"]},
            num_actions=12,
            history_length=history_length,
            history_includes_current=True,
            current_obs_dim=obs_dim,
            critic_velocity_slice=(45, 48),
            actor_obs_term_dims=term_dims,
            actor_hidden_dims=[64],
            critic_hidden_dims=[64],
        )

        cenet_history, current = actor_critic.split_actor_history(obs)

        self.assertEqual(tuple(cenet_history.shape), (batch_size, history_length * obs_dim))
        self.assertTrue(torch.equal(cenet_history, expected_ordered[:, :history_length].reshape(batch_size, -1)))
        self.assertTrue(torch.equal(current, expected_ordered[:, -1]))
        self.assertEqual(actor_critic.actor.in_features, source_history_length * obs_dim)

    def test_reference_current_reconstruction_targets_actor_current_frame(self) -> None:
        from gogo_learn.dreamwaq.model import DreamWaQActorCritic

        frames = torch.zeros(1, 6, 2)
        frames[:, -2, :] = 1.0
        frames[:, -1, :] = 2.0
        obs = TensorDict(
            {"policy": frames.reshape(1, -1), "critic": torch.zeros(1, 3)},
            batch_size=[1],
        )
        actor_critic = DreamWaQActorCritic(
            obs=obs,
            obs_groups={"policy": ["policy"], "critic": ["critic"]},
            num_actions=2,
            history_length=5,
            history_includes_current=True,
            current_obs_dim=2,
            critic_velocity_slice=(0, 3),
            actor_obs_term_dims=[2],
            actor_hidden_dims=[4],
            critic_hidden_dims=[4],
        )
        with torch.no_grad():
            for parameter in actor_critic.cenet.parameters():
                parameter.zero_()

        losses = actor_critic.cenet_loss(obs, torch.zeros(1, 3))

        self.assertAlmostEqual(float(losses["reconstruction"]), 4.0, places=6)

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
