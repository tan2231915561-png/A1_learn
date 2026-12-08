from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from gogo_learn.dreamwaq.terrain_progress import traversal_outcome

ROOT = Path(__file__).resolve().parents[1]


def load_progress():
    path = ROOT / "gogo_learn/dreamwaq/terrain_progress.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("terrain_progress_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TerrainRecoveryProgressTest(unittest.TestCase):
    def test_stalls_demote_but_stand_and_turn_do_not(self):
        module = load_progress()
        self.assertIsNotNone(module, "Missing traversal-aware curriculum decisions")
        outcomes = module.traversal_outcome(
            progress=torch.tensor([0.2, 0.0, 0.0, 5.0, 5.0, 0.0]),
            expected_distance=torch.tensor([10.0, 0.0, 0.0, 10.0, 10.0, 10.0]),
            eligible=torch.tensor([True, False, False, True, True, True]),
            active=torch.tensor([True, True, True, True, True, False]),
            terminated=torch.tensor([False, False, False, False, True, True]),
            timed_out=torch.tensor([True, True, True, True, False, True]),
            crossing_distance=4.0,
        )
        self.assertEqual(outcomes["promote"].tolist(), [False, False, False, True, False, False])
        self.assertEqual(outcomes["demote"].tolist(), [True, False, False, False, True, False])
        self.assertEqual(outcomes["stalled"].tolist(), [True, False, False, False, False, False])

    def test_crossing_is_directional_not_walked_distance(self):
        module = load_progress()
        self.assertIsNotNone(module)
        outcome = module.traversal_outcome(
            progress=torch.tensor([-5.0, 0.0, 4.1]), expected_distance=torch.tensor([8.0, 8.0, 8.0]),
            eligible=torch.ones(3, dtype=torch.bool), active=torch.ones(3, dtype=torch.bool),
            terminated=torch.zeros(3, dtype=torch.bool), timed_out=torch.ones(3, dtype=torch.bool),
            crossing_distance=4.0,
        )
        self.assertEqual(outcome["promote"].tolist(), [False, False, True])
        self.assertEqual(outcome["demote"].tolist(), [True, True, False])

    def test_body_collision_does_not_include_soft_joint_limit(self):
        path = ROOT / "isaaclab_ext/a1_locomotion/mdp.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "non_foot_contact_count"]
        self.assertEqual(len(funcs), 1, "Missing independent body-contact penalty")
        namespace = {"torch": torch, "SceneEntityCfg": object}
        exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), namespace)
        force = torch.zeros(3, 10, 2, 3)
        force[1, 0, 0, 2] = 0.5
        force[2, -1, :, 2] = 2.0
        sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w_history=force))
        env = SimpleNamespace(scene=SimpleNamespace(sensors={"contact_forces": sensor}))
        count = namespace["non_foot_contact_count"](env, 0.1, SimpleNamespace(name="contact_forces", body_ids=slice(None)))
        torch.testing.assert_close(count, torch.tensor([0.0, 1.0, 2.0]))
        recent_count = namespace["non_foot_contact_count"](
            env, 0.1, SimpleNamespace(name="contact_forces", body_ids=slice(None)), history_length=1
        )
        torch.testing.assert_close(recent_count, torch.tensor([0.0, 1.0, 0.0]))
        force[0, 1, 0, 2] = 1.0
        recent_count = namespace["non_foot_contact_count"](
            env, 0.1, SimpleNamespace(name="contact_forces", body_ids=slice(None)), history_length=2
        )
        torch.testing.assert_close(recent_count, torch.tensor([1.0, 1.0, 0.0]))

    def test_reset_metrics_do_not_count_prior_episode_twice(self):
        path = ROOT / "isaaclab_ext/a1_locomotion/terrain_traversal_command.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TerrainTraversalCommand")
        namespace = {"torch": torch, "CategoricalVelocityCommand": object, "traversal_outcome": traversal_outcome}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), namespace)
        command = object.__new__(namespace[cls.name])
        sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w_history=torch.zeros(2, 10, 1, 3)))
        scene = SimpleNamespace(sensors={"contact_forces": sensor})
        command._env = SimpleNamespace(scene=scene, episode_length_buf=torch.tensor([1, 0]))
        command.robot = SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=torch.zeros(2, 3), root_ang_vel_b=torch.zeros(2, 3)))
        command.vel_command_b = torch.tensor([[0.5, 0.0, 0.2], [0.5, 0.0, 0.2]])
        command._sums = torch.zeros(2, 3)
        command._sample_count = torch.zeros(2)
        command._last_sample_step = torch.full((2,), -1, dtype=torch.long)
        command._contact_ids = [0]
        command._record_samples(torch.arange(2))
        command._record_samples(torch.arange(2))
        torch.testing.assert_close(command._sample_count, torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(command._sums[:, 0], torch.tensor([0.5, 0.0]))
        command._env.episode_length_buf[:] = torch.tensor([2, 1])
        command._record_samples(torch.arange(2))
        torch.testing.assert_close(command._sample_count, torch.tensor([2.0, 1.0]))
        torch.testing.assert_close(command._sums[:, 1], torch.tensor([0.4, 0.2]))

    def test_curriculum_guard_and_command_outcomes(self):
        path = ROOT / "isaaclab_ext/a1_locomotion/terrain_traversal_command.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "terrain_traversal_curriculum")
        namespace = {"torch": torch}
        exec(compile(ast.Module(body=[func], type_ignores=[]), str(path), "exec"), namespace)
        levels = torch.tensor([3, 3, 3])
        updates = []
        def update(ids, up, down):
            levels[ids] += up.long() - down.long()
            updates.append((up.clone(), down.clone()))
        term = SimpleNamespace(completed_outcomes=lambda ids: {
            "promote": torch.tensor([True, False, False]), "demote": torch.tensor([False, True, False])})
        env = SimpleNamespace(device="cpu", scene=SimpleNamespace(terrain=SimpleNamespace(terrain_levels=levels, update_env_origins=update)),
                              command_manager=SimpleNamespace(get_term=lambda _: term),
                              reset_terminated=torch.zeros(3, dtype=torch.bool), reset_time_outs=torch.ones(3, dtype=torch.bool))
        namespace[func.name](env, torch.arange(3))
        self.assertEqual(updates, [])
        namespace[func.name](env, torch.arange(3))
        torch.testing.assert_close(levels, torch.tensor([4, 2, 3]))

    def test_partial_resets_log_each_completed_episode_once(self):
        path = ROOT / "isaaclab_ext/a1_locomotion/terrain_traversal_command.py"
        cls = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.ClassDef))
        class Parent:
            def reset(self, ids):
                return {}
        namespace = {"torch": torch, "CategoricalVelocityCommand": Parent, "traversal_outcome": traversal_outcome}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), namespace)
        command = object.__new__(namespace[cls.name])
        command.num_envs, command.device = 2, "cpu"
        command.terrain_names = ["flat", "rough"]
        command.column_labels = torch.tensor([0, 1])
        command._env = SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_levels=torch.tensor([2, 2]), terrain_types=torch.tensor([1, 1]))))
        command._sums = torch.zeros(2, 3)
        command._sample_count = torch.ones(2)
        command._last_sample_step = torch.ones(2, dtype=torch.long)
        command._completed = torch.tensor([True, False])
        command._recent = torch.zeros(2, 9)
        command._recent[0, :2] = 1
        first = command.reset(torch.tensor([0]))
        self.assertEqual(float(torch.as_tensor(first["terrain/rough/traversal_success_rate"]).mean()), 1.0)
        command._completed[1] = True
        command._recent[1, 0] = 1
        second = command.reset(torch.tensor([1]))
        self.assertEqual(float(torch.as_tensor(second["terrain/rough/traversal_success_rate"]).mean()), 0.0)
        repeated = command.reset(torch.tensor([0]))
        self.assertNotIn("terrain/rough/traversal_success_rate", repeated)

    def test_logger_keeps_terrain_keys_from_later_reset_batches(self):
        path = ROOT / "gogo_learn/dreamwaq/amp_rsl_rl.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        runner_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DreamWaQAMPOnPolicyRunner")
        method = next(n for n in runner_cls.body if isinstance(n, ast.FunctionDef) and n.name == "log")
        probe_cls = ast.ClassDef(name="LogProbe", bases=[ast.Name(id="Parent", ctx=ast.Load())], keywords=[], body=[method], decorator_list=[])
        class Parent:
            def log(self, locs, **kwargs):
                return locs
        namespace = {"torch": torch, "Parent": Parent}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[probe_cls], type_ignores=[])), str(path), "exec"), namespace)
        runner = namespace["LogProbe"]()
        runner.device, runner.writer = "cpu", None
        tag = "Metrics/base_velocity/terrain/rough/traversal_success_rate"
        result = runner.log({"ep_infos": [{"other": 1.0}, {tag: torch.tensor([0.0, 1.0])}], "loss_dict": {}})
        self.assertEqual(result["ep_infos"][0][tag].numel(), 0)
        values = torch.cat([info[tag] for info in result["ep_infos"] if tag in info])
        torch.testing.assert_close(values, torch.tensor([0.0, 1.0]))

    def test_steps_without_resets_do_not_repeat_terrain_episodes(self):
        path = ROOT / "isaaclab_ext/a1_locomotion/envs.py"
        cls = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.ClassDef) and n.name == "DreamWaQAMPEnv")
        step = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "step")
        tag = "Metrics/base_velocity/terrain/rough/traversal_success_rate"
        class Parent:
            def step(self, action):
                if self.next_episode is not None:
                    self.extras["log"] = {tag: torch.tensor([self.next_episode]), "unrelated": 2.0}
                return {}, torch.zeros(1), torch.tensor([self.next_episode is not None]), torch.zeros(1, dtype=torch.bool), self.extras
        probe_cls = ast.ClassDef(name="StepProbe", bases=[ast.Name(id="Parent", ctx=ast.Load())], keywords=[], body=[step], decorator_list=[])
        namespace = {"torch": torch, "Parent": Parent}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[probe_cls], type_ignores=[])), str(path), "exec"), namespace)
        env = namespace["StepProbe"]()
        env.cfg = SimpleNamespace(terrain_posture_enabled=False)
        env.extras = {"log": {"unrelated": 1.0}}
        env._amp_terminal_mask = torch.zeros(1, dtype=torch.bool)
        env._amp_terminal_state = torch.zeros(1, 31)
        env._amp_expert_reset_enabled = False
        reports = []
        for event in [1.0, None, None, 0.0, None]:
            env.next_episode = event
            reports.append(env.step(torch.zeros(1, 12))[-1]["log"])
        values = torch.cat([info[tag] for info in reports if tag in info])
        torch.testing.assert_close(values, torch.tensor([1.0, 0.0]))
        self.assertIn(tag, reports[0])
        self.assertNotIn(tag, reports[-1])


if __name__ == "__main__":
    unittest.main()
