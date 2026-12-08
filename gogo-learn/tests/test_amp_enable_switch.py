from __future__ import annotations

import json
import math
import ast
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from gogo_learn.dreamwaq.amp_rsl_rl import DreamWaQAMPPPO
from tests.test_dreamwaq_amp_training_regressions import _make_env, _make_policy, _observations


ROOT = Path(__file__).resolve().parents[1]


def training_helpers():
    tree = ast.parse((ROOT / "training/isaaclab_train.py").read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    scope = {"os": os, "Path": Path, "math": math}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "isaaclab_train.py", "exec", flags=__import__("__future__").annotations.compiler_flag), scope)
    return scope


class AmpConfigurationTest(unittest.TestCase):
    def test_config_only_disabling_propagates_without_environment_variable(self):
        helpers = training_helpers()
        agent = SimpleNamespace(algorithm=SimpleNamespace(amp_enabled=False))
        env = SimpleNamespace(amp_enabled=True, amp_expert_state_initialization=True,
                              observations=SimpleNamespace(amp_state=object()))
        with patch.dict(os.environ, {}, clear=True):
            helpers["_gogo_apply_amp_diagnostic_overrides"](agent)
            helpers["_gogo_apply_terrain_and_command_overrides"](env, agent)
        self.assertFalse(env.amp_enabled)
        self.assertFalse(env.amp_expert_state_initialization)
        self.assertIsNone(env.observations.amp_state)

    def test_off_propagates_to_algorithm_and_environment_before_construction(self):
        helpers = training_helpers()
        agent = SimpleNamespace(algorithm=SimpleNamespace(amp_enabled=True, amp_task_reward_lerp=.9))
        env = SimpleNamespace(observations=SimpleNamespace(amp_state=object()), amp_expert_state_initialization=True)
        with patch.dict(os.environ, {"GOGO_AMP_ENABLED": "off"}, clear=True):
            helpers["_gogo_apply_amp_diagnostic_overrides"](agent)
            helpers["_gogo_apply_terrain_and_command_overrides"](env)
        self.assertFalse(agent.algorithm.amp_enabled)
        self.assertEqual(agent.algorithm.amp_task_reward_lerp, 1.)
        self.assertFalse(env.amp_enabled)
        self.assertFalse(env.amp_expert_state_initialization)
        self.assertIsNone(env.observations.amp_state)

    def test_invalid_switch_is_rejected(self):
        helpers = training_helpers()
        with patch.dict(os.environ, {"GOGO_AMP_ENABLED": "maybe"}, clear=True):
            for name in ("_gogo_apply_amp_diagnostic_overrides", "_gogo_apply_terrain_and_command_overrides"):
                with self.assertRaises(ValueError):
                    helpers[name](SimpleNamespace())

    def test_stale_reset_flags_cannot_mutate_disabled_amp(self):
        helpers = training_helpers()
        calls = []
        alg = SimpleNamespace(amp_enabled=False,
            reset_amp_normalizer=lambda: calls.append("normalizer"),
            reset_amp_optimizer_state=lambda: calls.append("optimizer"),
            reset_amp_replay=lambda: calls.append("replay"))
        with patch.dict(os.environ, {"GOGO_AMP_NORMALIZER_RESET": "1", "GOGO_AMP_OPTIMIZER_RESET": "1", "GOGO_AMP_REPLAY_RESET": "1"}, clear=True):
            for name in ("normalizer", "optimizer", "replay"):
                helpers[f"_gogo_reset_amp_{name}_if_requested"](SimpleNamespace(alg=alg))
        self.assertEqual(calls, [])

    def test_off_environment_step_keeps_terrain_logs_without_amp_capture(self):
        class Base:
            def step(self, action):
                return ("observations", "task reward", False, False, self.extras)
        tree = ast.parse((ROOT / "isaaclab_ext/a1_locomotion/envs.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DreamWaQAMPEnv")
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "step"]
        cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
        scope = {"Base": Base, "torch": torch}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), "envs.py", "exec"), scope)
        env = scope["DreamWaQAMPEnv"]()
        env.amp_enabled = False
        env.extras = {"log": {"Metrics/base_velocity/terrain/stale": 1, "Episode_Reward/tracking": 2}}
        result = env.step(None)
        self.assertEqual(result[1], "task reward")
        self.assertNotIn("amp_terminal_state", result[-1])
        self.assertEqual(result[-1]["log"], {"Episode_Reward/tracking": 2})


class AmpEnableSwitchTest(unittest.TestCase):
    def make_algorithm(self, enabled=False, **kwargs):
        obs = _observations()
        if not enabled:
            del obs["amp_state"]
        policy = _make_policy(obs)
        algorithm = DreamWaQAMPPPO(
            policy, device="cpu", num_learning_epochs=1, num_mini_batches=1,
            adaboot=False, amp_enabled=enabled,
            amp_manifest_path=str(ROOT / "data/amp/a1_pace_mpc_v1/manifest.json") if enabled else "missing-expert-manifest.json",
            amp_discriminator_hidden_dims=(8,), amp_replay_buffer_size=32,
            amp_batch_size=4, amp_gradient_penalty_coef=1.0,
            **kwargs,
        )
        algorithm.env = _make_env()
        return algorithm, obs

    def test_independent_weights_reach_ppo_storage_and_metrics(self):
        algorithm, obs = self.make_algorithm(
            True, amp_reward_mode="weighted", amp_task_reward_weight=.8, amp_style_reward_weight=.7)
        algorithm.init_storage("rl", 4, 1, obs, [12])
        task = torch.tensor([1., -.5, .3, -.2])
        with torch.inference_mode():
            algorithm.act(obs)
            next_obs = _observations()
            style = algorithm.amp_discriminator.reward(
                obs["amp_state"], next_obs["amp_state"], algorithm.amp_normalizer,
                amp_reward_coef=algorithm.amp_reward_coef, time_step=algorithm.amp_time_step)
            algorithm.process_env_step(next_obs, task, torch.zeros(4, dtype=torch.bool), {})
        torch.testing.assert_close(algorithm.storage.rewards[0, :, 0], .8 * task + .7 * style)
        metrics = algorithm._take_amp_rollout_metrics()
        self.assertAlmostEqual(metrics["Metrics/AMP/task_reward_weighted_mean"], float((.8 * task).mean()))
        self.assertAlmostEqual(metrics["Metrics/AMP/style_reward_weighted_mean"], float((.7 * style).mean()))

    def test_independent_weights_reject_nonfinite_or_negative_values(self):
        for key in ("amp_task_reward_weight", "amp_style_reward_weight"):
            for value in (-.1, float("nan"), float("inf")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.make_algorithm(True, amp_reward_mode="weighted", **{key: value})

    def test_independent_weights_runtime_overrides(self):
        helpers = training_helpers()
        cfg = SimpleNamespace(algorithm=SimpleNamespace(
            amp_reward_mode="lerp", amp_task_reward_weight=1., amp_style_reward_weight=1.))
        env = {"GOGO_AMP_REWARD_MODE": "weighted", "GOGO_AMP_TASK_REWARD_WEIGHT": ".8",
               "GOGO_AMP_STYLE_REWARD_WEIGHT": ".7"}
        with patch.dict(os.environ, env, clear=True):
            helpers["_gogo_apply_amp_diagnostic_overrides"](cfg)
        self.assertEqual(cfg.algorithm.amp_reward_mode, "weighted")
        self.assertEqual(cfg.algorithm.amp_task_reward_weight, .8)
        self.assertEqual(cfg.algorithm.amp_style_reward_weight, .7)
        for key in ("GOGO_AMP_TASK_REWARD_WEIGHT", "GOGO_AMP_STYLE_REWARD_WEIGHT"):
            with patch.dict(os.environ, {**env, key: "nan"}, clear=True), self.assertRaises(ValueError):
                helpers["_gogo_apply_amp_diagnostic_overrides"](cfg)

    def test_off_does_not_require_experts_or_allocate_replay(self):
        with patch("gogo_learn.dreamwaq.amp_rsl_rl.AMPExpertDataset", side_effect=AssertionError("expert data loaded")):
            algorithm, _ = self.make_algorithm()
        self.assertIsNone(algorithm.amp_dataset)
        self.assertIsNone(algorithm.amp_replay)
        self.assertTrue(all(not p.requires_grad for p in algorithm.amp_discriminator.parameters()))
        self.assertEqual([g["name"] for g in algorithm.optimizer.param_groups], ["actor_critic", "amp_trunk", "amp_head"])

    def test_off_updates_task_learning_but_preserves_all_amp_state(self):
        torch.manual_seed(23)
        algorithm, obs = self.make_algorithm()
        algorithm.init_storage("rl", 4, 2, obs, [12])
        task_reward = torch.tensor([1., -.2, .3, .7])
        frozen = {k: v.clone() for k, v in algorithm.amp_discriminator.state_dict().items()}
        normalizer = {k: v.clone() for k, v in algorithm.amp_normalizer.state_dict().items()}
        # Populate dormant Adam moments as a resumed AMP checkpoint would.
        amp_parameter = next(algorithm.amp_discriminator.parameters())
        algorithm.optimizer.state[amp_parameter] = {
            "step": torch.tensor(12.), "exp_avg": torch.full_like(amp_parameter, .2),
            "exp_avg_sq": torch.full_like(amp_parameter, .3),
        }
        moments = {k: v.clone() for k, v in algorithm.optimizer.state[amp_parameter].items()}
        actor = [p.clone().detach() for p in algorithm.policy.actor.actor_core.parameters()]
        critic = [p.clone().detach() for p in algorithm.policy.critic.parameters()]
        cenet = [p.clone().detach() for p in algorithm.policy.cenet.parameters()]
        with torch.inference_mode():
            for _ in range(2):
                algorithm.act(obs)
                next_obs = _observations()
                del next_obs["amp_state"]
                algorithm.process_env_step(next_obs, task_reward, torch.zeros(4, dtype=torch.bool), {})
                obs = next_obs
            torch.testing.assert_close(algorithm.storage.rewards[:2, :, 0], task_reward.expand(2, -1), rtol=0, atol=0)
            algorithm.compute_returns(obs)
        with patch.object(algorithm.amp_discriminator, "reward", side_effect=AssertionError("AMP reward computed")):
            losses = algorithm.update()
        self.assertEqual(algorithm.amp_update_count, 0)
        self.assertEqual(losses["Metrics/AMP/enabled"], 0.)
        self.assertNotIn("amp_discriminator", losses)
        for k, value in frozen.items():
            torch.testing.assert_close(algorithm.amp_discriminator.state_dict()[k], value, rtol=0, atol=0)
        for k, value in normalizer.items():
            torch.testing.assert_close(algorithm.amp_normalizer.state_dict()[k], value, rtol=0, atol=0)
        for k, value in moments.items():
            torch.testing.assert_close(algorithm.optimizer.state[amp_parameter][k], value, rtol=0, atol=0)
        for old, parameters in [(actor, algorithm.policy.actor.actor_core.parameters()),
                                (critic, algorithm.policy.critic.parameters()),
                                (cenet, algorithm.policy.cenet.parameters())]:
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(old, parameters)))

    def test_amp_checkpoint_survives_off_and_can_be_enabled_again(self):
        enabled, _ = self.make_algorithm(True)
        enabled.amp_update_count = 37
        enabled.amp_normalizer.update(torch.ones(4, 31))
        original = enabled.amp_state_dict()
        disabled, _ = self.make_algorithm(False)
        disabled.load_amp_state_dict(original)
        frozen = disabled.amp_state_dict()
        self.assertFalse(frozen["amp_enabled"])
        self.assertEqual(frozen["amp_update_count"], 37)
        self.assertEqual(frozen["amp_replay_size"], 0)
        enabled_again, _ = self.make_algorithm(True)
        enabled_again.load_amp_state_dict(frozen)
        self.assertTrue(enabled_again.amp_enabled)
        for key, value in original["amp_discriminator_state_dict"].items():
            torch.testing.assert_close(enabled_again.amp_discriminator.state_dict()[key], value, rtol=0, atol=0)
        for key, value in original["amp_normalizer_state_dict"].items():
            torch.testing.assert_close(enabled_again.amp_normalizer.state_dict()[key], value, rtol=0, atol=0)

    def test_on_keeps_discriminator_reward_replay_and_learning_active(self):
        torch.manual_seed(41)
        algorithm, obs = self.make_algorithm(True)
        algorithm.init_storage("rl", 4, 2, obs, [12])
        before = [p.detach().clone() for p in algorithm.amp_discriminator.parameters()]
        task_reward = torch.ones(4)
        with torch.inference_mode():
            for _ in range(2):
                algorithm.act(obs)
                next_obs = _observations()
                style_reward = algorithm.amp_discriminator.reward(
                    obs["amp_state"], next_obs["amp_state"], algorithm.amp_normalizer,
                    amp_reward_coef=algorithm.amp_reward_coef, time_step=algorithm.amp_time_step)
                algorithm.process_env_step(next_obs, task_reward, torch.zeros(4, dtype=torch.bool), {})
                expected = algorithm.amp_task_reward_lerp * task_reward + (1 - algorithm.amp_task_reward_lerp) * style_reward
                torch.testing.assert_close(algorithm.storage.rewards[algorithm.storage.step - 1, :, 0], expected)
                obs = next_obs
            algorithm.compute_returns(obs)
        losses = algorithm.update()
        self.assertEqual(algorithm.amp_update_count, 1)
        self.assertEqual(len(algorithm.amp_replay), 8)
        self.assertEqual(losses["Metrics/AMP/training_enabled"], 1.)
        self.assertIn("amp_discriminator", losses)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, algorithm.amp_discriminator.parameters())))


class AmpModeLauncherTest(unittest.TestCase):
    def settings(self, mode):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model_26498.pt"
            checkpoint.touch()
            result = subprocess.run([
                "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                str(ROOT / "training/start_amp_terrain_curriculum_long_run.ps1"),
                "-Checkpoint", str(checkpoint), "-AmpMode", mode, "-Iterations", "7500",
                "-NumEnvs", "4096", "-FlatTerrainRatio", "0.75", "-DryRun",
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)

    def test_off_reports_pure_task_no_amp_training_or_replay(self):
        settings = self.settings("Off")
        self.assertFalse(settings["AmpEnabled"])
        self.assertFalse(settings["AmpTrainingEnabled"])
        self.assertEqual(settings["TaskWeight"], 1.)
        self.assertEqual(settings["AmpWeight"], 0.)
        self.assertEqual(settings["AmpBatch"], 0)
        self.assertEqual(settings["ReplayCapacity"], 0)
        self.assertTrue(settings["LoadOptimizer"])
        self.assertEqual(settings["Iterations"], 7500)

    def test_on_preserves_existing_mix_and_scaled_amp_resources(self):
        settings = self.settings("On")
        self.assertTrue(settings["AmpEnabled"])
        self.assertTrue(settings["AmpTrainingEnabled"])
        self.assertAlmostEqual(settings["TaskWeight"], .9)
        self.assertAlmostEqual(settings["AmpWeight"], .1)
        self.assertEqual(settings["AmpBatch"], 24576)
        self.assertEqual(settings["ReplayCapacity"], 1000000)


if __name__ == "__main__":
    unittest.main()
