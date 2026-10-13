from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from tensordict import TensorDict

from tests.pace_test_app import simulation_app  # noqa: F401

from gogo_learn.dreamwaq.amp_contract import AMP_STATE_DIM
from gogo_learn.dreamwaq.amp_rsl_rl import DreamWaQAMPPPO, combine_task_and_amp_reward
from gogo_learn.dreamwaq.amp_style import AMPDiscriminator, AMPReplayBuffer, AMPStateNormalizer
from gogo_learn.dreamwaq.amp_rsl_rl import terrain_amp_weight


class _ExpertStub:
    def sample_random(self, batch_size: int):
        return torch.zeros(batch_size, AMP_STATE_DIM), torch.ones(batch_size, AMP_STATE_DIM)


class AmpReferenceAlgorithmTest(unittest.TestCase):
    def test_additive_reward_contract(self) -> None:
        task_reward = torch.tensor([1.0, -0.5])
        amp_reward = torch.tensor([0.25, 0.75])

        result = combine_task_and_amp_reward(task_reward, amp_reward)

        self.assertTrue(torch.equal(result, torch.tensor([1.25, 0.25])))

    def test_terrain_amp_weight_decreases_with_level_and_respects_floor(self) -> None:
        levels = torch.tensor([0, 1, 2, 3, 4])
        weights = terrain_amp_weight(levels, max_level=5, base_weight=0.25, min_weight=0.02)
        self.assertTrue(torch.all(weights[:-1] >= weights[1:]))
        self.assertAlmostEqual(float(weights[0]), 0.25)
        self.assertAlmostEqual(float(weights[-1]), 0.02)

    def test_terrain_amp_weight_handles_single_level(self) -> None:
        levels = torch.tensor([0, 9])
        weights = terrain_amp_weight(levels, max_level=1, base_weight=0.5, min_weight=0.05)
        self.assertTrue(torch.equal(weights, torch.full((2,), 0.05)))

    @staticmethod
    def _make_observation(batch_size: int = 4) -> TensorDict:
        return TensorDict(
            {
                "policy": torch.randn(batch_size, 270),
                "critic": torch.randn(batch_size, 705),
                "velocity_target": torch.randn(batch_size, 3),
                "amp_state": torch.randn(batch_size, AMP_STATE_DIM),
            },
            batch_size=[batch_size],
        )

    @staticmethod
    def _make_policy(obs: TensorDict):
        from gogo_learn.dreamwaq.model import DreamWaQActorCritic

        return DreamWaQActorCritic(
            obs=obs,
            obs_groups={"policy": ["policy"], "critic": ["critic"]},
            num_actions=12,
            history_length=5,
            history_includes_current=True,
            current_obs_dim=45,
            velocity_dim=3,
            context_dim=16,
            history_obs_group="policy",
            velocity_target_group="velocity_target",
            actor_hidden_dims=[16],
            critic_hidden_dims=[16],
            actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
            detach_cenet_for_actor=True,
        )

    def test_terminal_correction_replaces_only_done_rows(self) -> None:
        algorithm = DreamWaQAMPPPO.__new__(DreamWaQAMPPPO)
        algorithm._amp_current_state = torch.zeros(3, AMP_STATE_DIM)
        obs = TensorDict({"amp_state": torch.full((3, AMP_STATE_DIM), 10.0)}, batch_size=[3])
        extras = {
            "amp_terminal_state": torch.full((3, AMP_STATE_DIM), 20.0),
            "amp_terminal_mask": torch.tensor([False, True, True]),
        }

        result = algorithm._terminal_corrected_next_state(obs, torch.tensor([0, 1, 0]), extras)

        self.assertTrue(torch.equal(result[0], torch.full((AMP_STATE_DIM,), 10.0)))
        self.assertTrue(torch.equal(result[1], torch.full((AMP_STATE_DIM,), 20.0)))
        self.assertTrue(torch.equal(result[2], torch.full((AMP_STATE_DIM,), 10.0)))

    def test_terminal_correction_rejects_missing_done_buffer(self) -> None:
        algorithm = DreamWaQAMPPPO.__new__(DreamWaQAMPPPO)
        algorithm._amp_current_state = torch.zeros(1, AMP_STATE_DIM)
        obs = TensorDict({"amp_state": torch.zeros(1, AMP_STATE_DIM)}, batch_size=[1])

        with self.assertRaisesRegex(RuntimeError, "terminal"):
            algorithm._terminal_corrected_next_state(obs, torch.tensor([True]), {})

    def test_amp_training_loss_only_creates_discriminator_gradients(self) -> None:
        algorithm = DreamWaQAMPPPO.__new__(DreamWaQAMPPPO)
        algorithm.amp_dataset = _ExpertStub()
        algorithm.amp_normalizer = AMPStateNormalizer(torch.zeros(AMP_STATE_DIM), torch.ones(AMP_STATE_DIM))
        algorithm.amp_discriminator = AMPDiscriminator(state_dim=AMP_STATE_DIM, hidden_dims=(16, 8))
        algorithm.amp_instance_noise_std = 0.0
        algorithm.amp_gradient_penalty_coef = 1.0
        policy_state = torch.randn(8, AMP_STATE_DIM, requires_grad=True)
        policy_next = torch.randn(8, AMP_STATE_DIM, requires_grad=True)

        loss, metrics = algorithm._amp_training_loss(policy_state, policy_next)
        loss.backward()

        self.assertTrue(metrics["amp_discriminator"] > 0.0)
        self.assertIsNone(policy_state.grad)
        self.assertIsNone(policy_next.grad)
        self.assertTrue(any(parameter.grad is not None for parameter in algorithm.amp_discriminator.parameters()))

    def test_reset_amp_optimizer_state_preserves_policy_state(self) -> None:
        algorithm = DreamWaQAMPPPO.__new__(DreamWaQAMPPPO)
        actor_parameter = torch.nn.Parameter(torch.tensor(1.0))
        algorithm.amp_discriminator = torch.nn.Linear(1, 1)
        algorithm.optimizer = torch.optim.Adam(
            [
                {"params": [actor_parameter], "name": "actor_critic"},
                {"params": list(algorithm.amp_discriminator.parameters()), "name": "amp_head"},
            ],
            lr=1.0e-3,
        )

        loss = actor_parameter.square() + algorithm.amp_discriminator(torch.ones(1, 1)).square().sum()
        loss.backward()
        algorithm.optimizer.step()

        self.assertIn(actor_parameter, algorithm.optimizer.state)
        self.assertTrue(all(parameter in algorithm.optimizer.state for parameter in algorithm.amp_discriminator.parameters()))

        algorithm.reset_amp_optimizer_state()

        self.assertIn(actor_parameter, algorithm.optimizer.state)
        self.assertTrue(all(parameter not in algorithm.optimizer.state for parameter in algorithm.amp_discriminator.parameters()))

    def test_amp_rebuild_preserves_actor_and_cenet_adam_moments(self) -> None:
        algorithm = DreamWaQAMPPPO.__new__(DreamWaQAMPPPO)
        actor = torch.nn.Parameter(torch.tensor(1.0))
        cenet = torch.nn.Parameter(torch.tensor(2.0))
        algorithm.amp_discriminator = AMPDiscriminator(hidden_dims=(4,))
        algorithm.amp_normalizer = AMPStateNormalizer(torch.zeros(31), torch.ones(31))
        algorithm.amp_normalizer.update(torch.full((4, 31), 0.3))
        algorithm.amp_replay = AMPReplayBuffer(capacity=8, state_dim=31, device="cpu")
        algorithm.amp_replay.insert(torch.zeros(4, 31), torch.ones(4, 31), torch.zeros(4, dtype=torch.long))
        algorithm.optimizer = torch.optim.Adam([actor, *algorithm.amp_discriminator.parameters()])
        algorithm.cenet_optimizer = torch.optim.Adam([cenet])
        (actor.square() + algorithm.amp_discriminator(torch.ones(1, 62)).square().sum()).backward()
        algorithm.optimizer.step()
        cenet.square().backward()
        algorithm.cenet_optimizer.step()
        actor_moment = algorithm.optimizer.state[actor]["exp_avg"].clone()
        cenet_moment = algorithm.cenet_optimizer.state[cenet]["exp_avg"].clone()
        discriminator_weights = algorithm.amp_discriminator.net[0].weight.detach().clone()
        algorithm.amp_update_count = 123

        algorithm.reset_amp_training_state()

        torch.testing.assert_close(algorithm.optimizer.state[actor]["exp_avg"], actor_moment, rtol=0, atol=0)
        torch.testing.assert_close(algorithm.cenet_optimizer.state[cenet]["exp_avg"], cenet_moment, rtol=0, atol=0)
        assert actor.item() != 1.0 and cenet.item() != 2.0
        assert not torch.equal(discriminator_weights, algorithm.amp_discriminator.net[0].weight)
        assert all(p not in algorithm.optimizer.state for p in algorithm.amp_discriminator.parameters())
        assert len(algorithm.amp_replay) == 0 and algorithm.amp_update_count == 0
        assert torch.count_nonzero(algorithm.amp_normalizer.mean) == 0
        torch.testing.assert_close(algorithm.amp_normalizer.var, torch.ones(31, dtype=torch.float64))

    def test_rollout_metrics_report_weighted_rewards_and_motion_errors(self) -> None:
        algorithm = DreamWaQAMPPPO.__new__(DreamWaQAMPPPO)
        algorithm.amp_reward_mode = "lerp"
        algorithm.amp_task_reward_lerp = 0.1
        algorithm.amp_normalizer = AMPStateNormalizer(torch.zeros(31), torch.ones(31))
        algorithm._amp_height_target = 0.314
        algorithm._amp_current_command = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
        state = torch.zeros(2, 31)
        state[:, 30] = torch.tensor([0.314, 0.334])
        state[:, 13] = torch.tensor([0.1, -0.1])
        state[:, 14] = torch.tensor([0.2, -0.2])
        task, amp = torch.tensor([0.1, 0.3]), torch.tensor([0.02, 0.04])
        combined = 0.1 * task + 0.9 * amp

        algorithm._record_amp_rollout_metrics(state, task, amp, combined)
        metrics = algorithm._take_amp_rollout_metrics()

        self.assertAlmostEqual(metrics["Metrics/AMP/task_reward_weighted_mean"], 0.02, places=6)
        self.assertAlmostEqual(metrics["Metrics/AMP/style_reward_weighted_mean"], 0.027, places=6)
        self.assertAlmostEqual(metrics["Metrics/AMP/final_reward_mean"], 0.047, places=6)
        self.assertAlmostEqual(metrics["Metrics/AMP/policy_height_mean"], 0.324, places=6)
        self.assertAlmostEqual(metrics["Metrics/AMP/height_error_rms"], 0.0141421356, places=6)
        self.assertAlmostEqual(metrics["Metrics/AMP/lateral_velocity_error_rms"], 0.1, places=6)
        self.assertAlmostEqual(metrics["Metrics/AMP/vertical_velocity_rms"], 0.2, places=6)
        assert algorithm._amp_rollout_moments is None

    def test_joint_update_moves_discriminator_and_cenet_in_separate_domains(self) -> None:
        torch.manual_seed(17)
        obs = self._make_observation()
        policy = self._make_policy(obs)
        algorithm = DreamWaQAMPPPO(
            policy,
            device="cpu",
            num_learning_epochs=1,
            num_mini_batches=1,
            learning_rate=1.0e-3,
            cenet_learning_rate=1.0e-3,
            adaboot=False,
            amp_manifest_path=str(
                Path(__file__).resolve().parents[1] / "data/amp/a1_pace_mpc_v1/manifest.json"
            ),
            amp_discriminator_hidden_dims=(16, 8),
            amp_replay_buffer_size=64,
            amp_batch_size=8,
            amp_gradient_penalty_coef=1.0,
        )
        robot = SimpleNamespace(
            joint_names=[f"{leg}_{kind}_joint" for kind in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")],
            data=SimpleNamespace(joint_pos_limits=torch.tensor([[[-1.0, 1.0]] * 12])),
        )
        algorithm.env = SimpleNamespace(unwrapped=SimpleNamespace(
            scene={"robot": robot},
            action_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(_joint_ids=slice(None))),
        ))
        algorithm.init_storage("rl", 4, 2, obs, [12])
        current = obs
        with torch.inference_mode():
            for step in range(2):
                algorithm.act(current)
                next_obs = self._make_observation()
                done = torch.tensor([step == 0, False, False, False])
                terminal = torch.full((4, AMP_STATE_DIM), 9.0)
                algorithm.process_env_step(
                    next_obs,
                    torch.zeros(4),
                    done,
                    {
                        "amp_terminal_state": terminal,
                        "amp_terminal_mask": done,
                    },
                )
                current = next_obs
            algorithm.compute_returns(current)

        before_disc = [parameter.detach().clone() for parameter in algorithm.amp_discriminator.parameters()]
        before_cenet = [parameter.detach().clone() for parameter in policy.cenet.parameters()]
        losses = algorithm.update()

        disc_delta = sum((after - before).abs().sum().item() for after, before in zip(algorithm.amp_discriminator.parameters(), before_disc))
        cenet_delta = sum((after - before).abs().sum().item() for after, before in zip(policy.cenet.parameters(), before_cenet))
        self.assertGreater(disc_delta, 0.0)
        self.assertGreater(cenet_delta, 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(list(losses.values()))).all())
        self.assertIn("amp_discriminator_policy_mean", losses)
        self.assertIn("amp_discriminator_expert_mean", losses)
        self.assertIn("amp_discriminator_policy_accuracy", losses)
        self.assertIn("amp_discriminator_expert_accuracy", losses)
        self.assertIn("amp_discriminator_accuracy", losses)
        self.assertIn("amp_discriminator_policy_logit_std", losses)
        self.assertIn("amp_discriminator_expert_logit_std", losses)
        self.assertGreaterEqual(losses["amp_discriminator_policy_accuracy"], 0.0)
        self.assertLessEqual(losses["amp_discriminator_policy_accuracy"], 1.0)
        self.assertGreaterEqual(losses["amp_discriminator_expert_accuracy"], 0.0)
        self.assertLessEqual(losses["amp_discriminator_expert_accuracy"], 1.0)
        self.assertGreaterEqual(losses["amp_discriminator_accuracy"], 0.0)
        self.assertLessEqual(losses["amp_discriminator_accuracy"], 1.0)
        self.assertGreaterEqual(losses["amp_discriminator_policy_logit_std"], 0.0)
        self.assertGreaterEqual(losses["amp_discriminator_expert_logit_std"], 0.0)
        self.assertIn("amp_reward_std", losses)
        self.assertGreaterEqual(losses["amp_reward_std"], 0.0)
        cenet_ids = {id(parameter) for parameter in algorithm._cenet_parameters}
        optimizer_ids = {id(parameter) for group in algorithm.optimizer.param_groups for parameter in group["params"]}
        self.assertTrue(cenet_ids.isdisjoint(optimizer_ids))

    def test_environment_method_and_observation_term_share_base_height_definition(self) -> None:
        from types import SimpleNamespace

        from isaaclab.managers import SceneEntityCfg
        from isaaclab_ext.a1_locomotion import mdp as gogo_mdp
        from isaaclab_ext.a1_locomotion.envs import DreamWaQAMPEnv

        robot_data = SimpleNamespace(
            root_pos_w=torch.tensor([[0.0, 0.0, 0.45]]),
            root_lin_vel_b=torch.zeros(1, 3),
            root_ang_vel_b=torch.zeros(1, 3),
            joint_pos=torch.arange(12, dtype=torch.float32).reshape(1, 12),
            joint_vel=torch.ones(1, 12),
        )
        robot = SimpleNamespace(data=robot_data)
        scanner = SimpleNamespace(
            data=SimpleNamespace(
                ray_hits_w=torch.tensor([[[0.0, 0.0, 0.10], [0.0, 0.0, float("inf")]]])
            )
        )
        env = DreamWaQAMPEnv.__new__(DreamWaQAMPEnv)
        env.scene = {"robot": robot, "height_scanner": scanner}
        env.cfg = SimpleNamespace(observations=SimpleNamespace(amp_state=SimpleNamespace(
            base_height=SimpleNamespace(params={"sensor_cfg": SceneEntityCfg("height_scanner")})
        )))
        env._amp_joint_ids = torch.arange(12)

        state = env.get_amp_observations()
        term_height = gogo_mdp.amp_base_height(env, sensor_cfg=SceneEntityCfg("height_scanner"))

        self.assertEqual(state.shape, (1, AMP_STATE_DIM))
        self.assertTrue(torch.allclose(state[:, -1:], term_height))
        self.assertAlmostEqual(float(state[0, -1]), 0.35, places=6)
        # Prevent ManagerBasedEnv.__del__ from trying to close a __new__ instance.
        env._is_closed = True


if __name__ == "__main__":
    unittest.main()
