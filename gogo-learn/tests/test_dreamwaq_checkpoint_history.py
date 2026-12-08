from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from tensordict import TensorDict

from gogo_learn.dreamwaq.model import DreamWaQActorCritic
from gogo_learn.dreamwaq.runner import DreamWaQOnPolicyRunner


class DreamWaQCheckpointHistoryTest(unittest.TestCase):
    def configure(self, saved, path, env, policy):
        name = "gogo_learn.dreamwaq.checkpoint"
        self.assertIsNotNone(importlib.util.find_spec(name), "checkpoint history compatibility is missing")
        from gogo_learn.dreamwaq.checkpoint import apply_checkpoint_history
        apply_checkpoint_history(saved, path, env, policy)

    def configs(self):
        env = SimpleNamespace(observations=SimpleNamespace(policy=SimpleNamespace(history_length=6)))
        policy = SimpleNamespace(history_length=5, history_includes_current=True,
                                 current_obs_dim=45, reconstruction_target_group="cenet_target")
        return env, policy

    def test_saved_legacy_configuration_preserves_five_frame_inference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "params").mkdir()
            (root / "params/agent.yaml").write_text(
                "policy:\n  history_length: 5\n  history_includes_current: false\n"
                "  current_obs_dim: 45\n  critic_velocity_slice: !!python/tuple [45, 48]\n",
                encoding="utf-8",
            )
            env, policy = self.configs()
            self.configure({}, root / "model_33000.pt", env, policy)
            self.assertFalse(policy.history_includes_current)
            self.assertEqual(env.observations.policy.history_length, 5)
            self.assertIsNone(policy.reconstruction_target_group)

    def test_embedded_contract_preserves_six_frame_inference_without_run_directory(self):
        env, policy = self.configs()
        saved = {"dreamwaq_observation_contract": {
            "history_length": 5, "history_includes_current": True,
            "current_obs_dim": 45, "reconstruction_target_group": "cenet_target",
        }}
        self.configure(saved, Path("model.pt"), env, policy)
        self.assertTrue(policy.history_includes_current)
        self.assertEqual(env.observations.policy.history_length, 6)

    def test_training_preserves_task_timing_when_restoring_legacy_structure(self):
        from gogo_learn.dreamwaq.checkpoint import apply_checkpoint_history
        env, policy = self.configs()
        saved = {"dreamwaq_observation_contract": {
            "history_length": 5, "history_includes_current": False,
            "current_obs_dim": 45, "reconstruction_target_group": None,
            "cenet_sample_velocity": True, "actor_cenet_mode": "sample",
        }}
        apply_checkpoint_history(saved, "model_20097.pt", env, policy, restore_history=False)
        self.assertEqual(env.observations.policy.history_length, 6)
        self.assertTrue(policy.history_includes_current)
        self.assertEqual(policy.reconstruction_target_group, "cenet_target")
        self.assertTrue(policy.cenet_sample_velocity)
        self.assertEqual(policy.actor_cenet_mode, "sample")

    def test_training_rejects_checkpoint_from_wrong_encoding_stage(self):
        from gogo_learn.dreamwaq.checkpoint import apply_checkpoint_history
        for requested_sample in (False, True):
            with self.subTest(requested_sample=requested_sample):
                env, policy = self.configs()
                policy.cenet_sample_velocity = requested_sample
                policy.actor_cenet_mode = "sample" if requested_sample else "deterministic"
                saved = {"dreamwaq_observation_contract": {
                    "history_length": 5, "history_includes_current": False,
                    "current_obs_dim": 45, "reconstruction_target_group": None,
                    "cenet_sample_velocity": not requested_sample,
                    "actor_cenet_mode": "deterministic" if requested_sample else "sample",
                }}
                with self.assertRaisesRegex(ValueError, "matching.*migrat"):
                    apply_checkpoint_history(saved, "model.pt", env, policy, restore_history=False)
                self.assertEqual(policy.cenet_sample_velocity, requested_sample)
                self.assertEqual(env.observations.policy.history_length, 6)

    def test_unknown_continuation_contract_is_rejected_instead_of_guessed(self):
        env, policy = self.configs()
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "history contract"):
                self.configure({}, Path(directory) / "model.pt", env, policy)

    def make_policy(self, inclusive):
        obs = TensorDict({"policy": torch.randn(2, 45 * (5 + int(inclusive))),
                          "critic": torch.zeros(2, 235), "cenet_target": torch.zeros(2, 45)}, batch_size=[2])
        policy = DreamWaQActorCritic(
            obs, {"policy": ["policy"], "critic": ["critic"]}, 12,
            history_length=5, history_includes_current=inclusive, current_obs_dim=45,
            actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
            actor_hidden_dims=[32], critic_hidden_dims=[32],
            actor_obs_normalization=True,
        )
        return policy, obs

    def test_new_checkpoints_record_the_history_contract(self):
        policy, _ = self.make_policy(True)
        runner = DreamWaQOnPolicyRunner.__new__(DreamWaQOnPolicyRunner)
        runner.alg = SimpleNamespace(policy=policy, optimizer=torch.optim.Adam(policy.parameters()))
        runner.current_learning_iteration = 12
        runner.env = None
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.pt")
            runner.save(path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
        self.assertIn("dreamwaq_observation_contract", saved)
        self.assertTrue(saved["dreamwaq_observation_contract"]["history_includes_current"])

    def test_legacy_learned_weights_strictly_load_into_past_only_model(self):
        legacy, _ = self.make_policy(False)
        fixed, obs = self.make_policy(True)
        fixed.load_state_dict(legacy.state_dict(), strict=True)
        self.assertEqual(fixed.cenet.encoder[0].in_features, 225)
        self.assertEqual(fixed._actor_core.net[0].in_features, 64)
        self.assertTrue(torch.isfinite(fixed.act_inference(obs)).all())

    def test_scripted_actor_matches_past_only_model_with_shared_normalization(self):
        policy, obs = self.make_policy(True)
        policy.update_normalization(obs)
        policy.eval()
        torch.testing.assert_close(torch.jit.script(policy.actor)(obs["policy"]), policy.act_inference(obs))

    def test_generic_play_applies_checkpoint_history_before_creating_environment(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "training/isaaclab_play.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        main = next(node for node in tree.body if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Compare)
                    and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__")
        namespace = {"PLAY_SCRIPT": Path(r"D:\NVIDIA\IsaacLab\scripts\reinforcement_learning\rsl_rl\play.py"),
                     "REPO_ROOT": root}
        # Build the real patched upstream script without executing its simulator entry point.
        exec(compile(ast.Module(body=main.body[:-1], type_ignores=[]), str(path), "exec"), namespace)
        patched = namespace["source"]
        compile(patched, "patched_isaaclab_play.py", "exec")
        self.assertLess(patched.index("apply_checkpoint_history(loaded_dreamwaq"), patched.index("env = gym.make"))
        self.assertIn('state_dict = loaded_dreamwaq.get("model_state_dict")', patched)

    def test_wasd_play_applies_checkpoint_history_before_creating_environment(self):
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / "training/isaaclab_dreamwaq_teleop_follow.py").read_text(encoding="utf-8"))
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)]
        configure = next(node for node in calls if isinstance(node.func, ast.Name) and node.func.id == "apply_checkpoint_history")
        make = next(node for node in calls if isinstance(node.func, ast.Attribute) and node.func.attr == "make")
        self.assertLess(configure.lineno, make.lineno)

    def test_training_applies_migrated_checkpoint_history_before_creating_environment(self):
        import training.isaaclab_train as wrapper
        path = Path(wrapper.__file__)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # Select the simulator entry point, excluding path setup guards.
        main = next(node for node in tree.body if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Compare)
                    and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__")
        namespace = dict(vars(wrapper))
        namespace.update(TRAIN_SCRIPT=Path(r"D:\NVIDIA\IsaacLab\scripts\reinforcement_learning\rsl_rl\train.py"),
                         _verify_reference_rsl_runtime=lambda: None)
        exec(compile(ast.Module(body=main.body[:-1], type_ignores=[]), str(path), "exec"), namespace)
        patched = namespace["source"]
        compile(patched, "patched_isaaclab_train.py", "exec")
        self.assertLess(patched.index("_gogo_restore_migrated_checkpoint_contract(env_cfg"),
                        patched.index("env = gym.make"))
        patched_main = next(node for node in ast.parse(patched).body
                            if isinstance(node, ast.FunctionDef) and node.name == "main")
        restore_guard = next(node for node in patched_main.body if isinstance(node, ast.If)
                             and any(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                                     and call.func.id == "_gogo_restore_migrated_checkpoint_contract"
                                     for call in ast.walk(node)))
        paths = []
        # Upstream resolves its local resume_path after gym.make. The pre-create
        # restoration must work without that variable being assigned yet.
        scope = {"os": SimpleNamespace(environ={"GOGO_RESUME_PATH": "migrated_20097.pt"}),
                 "agent_cfg": SimpleNamespace(class_name="DreamWaQAMPOnPolicyRunner"),
                 "env_cfg": object(),
                 "_gogo_restore_migrated_checkpoint_contract": lambda env, agent, path: paths.append(path)}
        exec(compile(ast.Module(body=[restore_guard], type_ignores=[]), "restore_before_make.py", "exec"), scope)
        self.assertEqual(paths, ["migrated_20097.pt"])


if __name__ == "__main__":
    unittest.main()
