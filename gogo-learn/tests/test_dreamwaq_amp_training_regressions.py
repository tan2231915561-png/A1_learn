from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest

import torch
from tensordict import TensorDict

from gogo_learn.dreamwaq.amp_rsl_rl import DreamWaQAMPPPO
from gogo_learn.dreamwaq.model import ContextAidedEstimator, DreamWaQActorCritic


REPO_ROOT = Path(__file__).resolve().parents[1]
JOINT_NAMES = [f"{leg}_{kind}_joint" for kind in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]


def _make_env(joint_order=None):
    joint_order = list(range(12)) if joint_order is None else joint_order
    ranges = torch.tensor([1.6] * 4 + [5.2] * 4 + [1.8] * 4)
    robot = SimpleNamespace(
        joint_names=JOINT_NAMES,
        data=SimpleNamespace(joint_pos_limits=torch.stack((-ranges / 2, ranges / 2), dim=-1).unsqueeze(0)),
    )
    term = SimpleNamespace(_joint_ids=joint_order)
    return SimpleNamespace(unwrapped=SimpleNamespace(
        scene={"robot": robot}, action_manager=SimpleNamespace(get_term=lambda name: term),
    ))


def _make_policy(obs=None, *, noise_std_type="scalar"):
    if obs is None:
        obs = _observations()
    return DreamWaQActorCritic(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 12,
        history_length=5, history_includes_current=True, current_obs_dim=45,
        actor_obs_term_dims=[3, 3, 3, 12, 12, 12], velocity_target_group="velocity_target",
        actor_hidden_dims=[8], critic_hidden_dims=[8],
        cenet_encoder_hidden_dims=[8], cenet_decoder_hidden_dims=[8],
        noise_std_type=noise_std_type, detach_cenet_for_actor=True,
    )


def _observations():
    return TensorDict({
        "policy": torch.randn(4, 270), "critic": torch.randn(4, 705),
        "velocity_target": torch.randn(4, 3), "amp_state": torch.randn(4, 31),
    }, batch_size=[4])


class VelocitySamplingRegressionTest(unittest.TestCase):
    def test_disabled_velocity_sampling_uses_mean_even_with_gradients_and_force_sample(self):
        torch.manual_seed(4)
        estimator = ContextAidedEstimator(4, 2, context_dim=2, sample_velocity=False)
        history = torch.randn(32, 8)
        for force_sample in (False, True):
            with self.subTest(force_sample=force_sample):
                output = estimator(history, force_sample=force_sample)
                torch.testing.assert_close(output.velocity, output.velocity_mu, rtol=0, atol=0)
                self.assertTrue(output.velocity.requires_grad)
                self.assertFalse(torch.equal(output.context, output.latent_mu))

    def test_correct_velocity_prediction_has_zero_estimation_loss_and_finite_gradients(self):
        estimator = ContextAidedEstimator(4, 2, context_dim=2, sample_velocity=False)
        with torch.no_grad():
            for parameter in estimator.parameters():
                parameter.zero_()
        output = estimator(torch.zeros(128, 8))
        losses = estimator.loss(output, torch.zeros(128, 3), torch.zeros(128, 4))
        self.assertEqual(float(losses["estimation"]), 0.0)
        output.velocity.sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in estimator.encoder.parameters()))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in estimator.parameters()))

    def test_enabled_velocity_sampling_remains_stochastic(self):
        estimator = ContextAidedEstimator(4, 2, context_dim=2, sample_velocity=True)
        history = torch.randn(32, 8)
        first = estimator(history, force_sample=True)
        second = estimator(history, force_sample=True)
        self.assertFalse(torch.equal(first.velocity, second.velocity))
        torch.testing.assert_close(first.velocity_mu, second.velocity_mu)


class ActionStdRegressionTest(unittest.TestCase):
    def test_bounds_follow_joint_names_and_action_permutation(self):
        for order in (list(range(12)), [5, 0, 9, 2, 6, 1, 10, 3, 7, 4, 11, 8]):
            algorithm = DreamWaQAMPPPO.__new__(DreamWaQAMPPPO)
            algorithm.policy = _make_policy()
            algorithm.env = _make_env(order)
            with torch.no_grad():
                algorithm.policy.std.fill_(0.001)
            algorithm.policy.distribution = torch.distributions.Normal(torch.zeros(1, 12), algorithm.policy.std.unsqueeze(0))
            algorithm._clamp_action_std_per_joint()
            expected = torch.tensor([0.08] * 4 + [0.104] * 4 + [0.09] * 4)[order]
            torch.testing.assert_close(algorithm.policy.std, expected)

    def test_bounds_support_log_std(self):
        algorithm = DreamWaQAMPPPO.__new__(DreamWaQAMPPPO)
        algorithm.policy = _make_policy(noise_std_type="log")
        algorithm.env = _make_env()
        with torch.no_grad():
            algorithm.policy.log_std.fill_(-10.0)
        algorithm.policy.distribution = torch.distributions.Normal(torch.zeros(1, 12), algorithm.policy.log_std.exp().unsqueeze(0))
        algorithm._clamp_action_std_per_joint()
        torch.testing.assert_close(algorithm.policy.log_std.exp(), torch.tensor([0.08] * 4 + [0.104] * 4 + [0.09] * 4))

    def test_per_joint_projection_runs_between_optimizer_steps(self):
        torch.manual_seed(11)
        obs = _observations()
        policy = _make_policy(obs)
        algorithm = DreamWaQAMPPPO(
            policy, device="cpu", num_learning_epochs=2, num_mini_batches=1,
            adaboot=False, amp_manifest_path=str(REPO_ROOT / "data/amp/a1_pace_mpc_v1/manifest.json"),
            amp_discriminator_hidden_dims=(8,), amp_replay_buffer_size=32,
            amp_batch_size=4, amp_gradient_penalty_coef=1.0,
        )
        algorithm.env = _make_env()
        robot = algorithm.env.unwrapped.scene["robot"]
        robot.data.joint_pos_limits[:] = torch.tensor([-5.0, 5.0])
        algorithm.init_storage("rl", 4, 2, obs, [12])
        with torch.inference_mode():
            for _ in range(2):
                algorithm.act(obs)
                next_obs = _observations()
                algorithm.process_env_step(next_obs, torch.zeros(4), torch.zeros(4, dtype=torch.bool), {})
                obs = next_obs
            algorithm.compute_returns(obs)

        steps = []
        expected = torch.tensor([0.5] * 4 + [0.2] * 4 + [0.5] * 4)

        def check_previous_projection(optimizer, args, kwargs):
            if steps:
                torch.testing.assert_close(policy.std, expected)

        def perturb_std_after_step(optimizer, args, kwargs):
            steps.append(1)
            with torch.no_grad():
                policy.std.fill_(0.001)

        before = algorithm.optimizer.register_step_pre_hook(check_previous_projection)
        after = algorithm.optimizer.register_step_post_hook(perturb_std_after_step)
        try:
            losses = algorithm.update()
        finally:
            before.remove()
            after.remove()
        self.assertEqual(len(steps), 2)
        torch.testing.assert_close(policy.std, expected)
        self.assertTrue(torch.isfinite(torch.tensor(list(losses.values()))).all())


class ResetTimingRegressionTest(unittest.TestCase):
    def test_automatic_reset_does_not_advance_other_environments_delay_history(self):
        buffer_root = Path(os.environ.get("ISAACLAB_PATH", "D:/NVIDIA/IsaacLab")) / "source/isaaclab/isaaclab/utils/buffers"
        if not (buffer_root / "delay_buffer.py").is_file():
            self.skipTest("IsaacLab delay buffer source unavailable")
        package = ModuleType("reset_review_buffers")
        package.__path__ = [str(buffer_root)]
        sys.modules[package.__name__] = package
        for name in ("circular_buffer", "delay_buffer"):
            spec = importlib.util.spec_from_file_location(package.__name__ + "." + name, buffer_root / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        buffer = sys.modules[package.__name__ + ".delay_buffer"].DelayBuffer(4, 2, "cpu")
        buffer.set_time_lag(3)
        for tick in range(6):
            buffer.compute(torch.full((2, 1), float(tick)))
        before = buffer._circular_buffer.buffer[1].clone()

        class ResetBase:
            def _reset_idx(self, env_ids):
                buffer.reset(env_ids)

        tree = ast.parse((REPO_ROOT / "isaaclab_ext/a1_locomotion/envs.py").read_text(encoding="utf-8"))
        env_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DreamWaQAMPEnv")
        method = next(n for n in env_class.body if isinstance(n, ast.FunctionDef) and n.name == "_reset_idx")
        env_class.body = [method]
        env_class.bases = [ast.Name(id="ResetBase", ctx=ast.Load())]
        namespace = {"torch": torch, "Sequence": list, "ResetBase": ResetBase}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[env_class], type_ignores=[])), "envs.py", "exec"), namespace)
        env = namespace["DreamWaQAMPEnv"]()
        env.device = "cpu"
        env._amp_capture_terminal = False
        env._amp_expert_reset_enabled = True
        env._apply_flat_expert_reset = lambda env_ids: None
        forward_calls = []
        env.scene = SimpleNamespace(write_data_to_sim=lambda: buffer.compute(torch.tensor([[-9.0], [5.0]])))
        env.sim = SimpleNamespace(forward=lambda: forward_calls.append(1))
        env._reset_idx(torch.tensor([0]))
        torch.testing.assert_close(buffer._circular_buffer.buffer[1], before, rtol=0, atol=0)
        self.assertEqual(len(forward_calls), 1)
        output = buffer.compute(torch.tensor([[9.0], [6.0]]))
        self.assertEqual(float(output[1, 0]), 3.0)


if __name__ == "__main__":
    unittest.main()
