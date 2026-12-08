from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import os
import tempfile
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]


class _ManagerTermBase:
    def __init__(self, cfg, env):
        self.cfg = cfg
        self._env = env


def load_curriculum():
    path = ROOT / "isaaclab_ext/a1_locomotion/velocity_command_curriculum.py"
    if not path.exists():
        return None
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    namespace = {"torch": torch, "ManagerTermBase": _ManagerTermBase, "math": __import__("math")}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["VelocityTrackingCommandCurriculum"]


def make_env(step_dt=0.02):
    ranges = SimpleNamespace(lin_vel_x=(-0.6, 0.8), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.1, 1.1))
    command = SimpleNamespace(cfg=SimpleNamespace(ranges=ranges))
    weights = {"track_lin_vel_xy_exp": 1.0, "track_ang_vel_z_exp": 0.5}
    env = SimpleNamespace(
        device="cpu", common_step_counter=0, step_dt=step_dt,
        max_episode_length_s=20.0, max_episode_length=round(20.0 / step_dt),
        episode_length_buf=torch.zeros(4, dtype=torch.long),
        command_manager=SimpleNamespace(get_term=lambda _: command),
        reward_manager=SimpleNamespace(
            _episode_sums={name: torch.zeros(4) for name in weights},
            get_term_cfg=lambda name: SimpleNamespace(weight=weights[name]),
        ),
    )
    return env


def complete_episodes(env, ids, linear=0.9, angular=0.9, duration=20.0):
    env.episode_length_buf[ids] = round(duration / env.step_dt)
    for name, score in (("track_lin_vel_xy_exp", linear), ("track_ang_vel_z_exp", angular)):
        weight = env.reward_manager.get_term_cfg(name).weight
        env.reward_manager._episode_sums[name][ids] = score * duration * weight


class VelocityCommandCurriculumTest(unittest.TestCase):
    def make_term(self, env):
        cls = load_curriculum()
        self.assertIsNotNone(cls, "Missing reward-driven command curriculum")
        return cls(SimpleNamespace(params={}), env)

    def test_initial_reset_and_empty_reset_do_not_expand_or_count_episodes(self):
        env = make_env()
        term = self.make_term(env)
        term(env, torch.arange(4))
        env.common_step_counter = env.max_episode_length
        term(env, torch.tensor([], dtype=torch.long))
        self.assertEqual(env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x, (-0.6, 0.8))
        self.assertEqual(term.state_dict()["episode_count"], 0)

    def test_independent_axes_use_weighted_time_integral_and_hold_y_range(self):
        for dt in (0.01, 0.02):
            with self.subTest(dt=dt):
                env = make_env(dt)
                term = self.make_term(env)
                complete_episodes(env, [0, 1], linear=0.9, angular=0.7)
                env.common_step_counter = env.max_episode_length
                logged = term(env, torch.tensor([0, 1]))
                ranges = env.command_manager.get_term("base_velocity").cfg.ranges
                self.assertAlmostEqual(ranges.lin_vel_x[0], -0.8)
                self.assertAlmostEqual(ranges.lin_vel_x[1], 1.0)
                self.assertEqual(ranges.ang_vel_z, (-1.1, 1.1))
                self.assertEqual(ranges.lin_vel_y, (-0.3, 0.3))
                self.assertAlmostEqual(logged["linear_tracking"], 0.9)
                self.assertAlmostEqual(logged["angular_tracking"], 0.7)
                self.assertAlmostEqual(logged["x_max"], 1.0)

    def test_async_resets_are_aggregated_and_cannot_expand_each_physics_step(self):
        env = make_env()
        term = self.make_term(env)
        complete_episodes(env, [0], linear=0.6, angular=0.6)
        env.common_step_counter = 400
        term(env, torch.tensor([0]))
        complete_episodes(env, [1], linear=1.0, angular=1.0)
        env.common_step_counter = 1001
        logged = term(env, torch.tensor([1]))
        self.assertAlmostEqual(logged["linear_tracking"], 0.8)
        self.assertEqual(env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x, (-0.6, 0.8))
        complete_episodes(env, [2, 3])
        env.common_step_counter = 1002
        term(env, torch.tensor([2, 3]))
        self.assertEqual(env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x, (-0.6, 0.8))

    def test_short_failed_episode_cannot_look_like_full_score(self):
        env = make_env()
        term = self.make_term(env)
        complete_episodes(env, [0, 1], linear=1.0, angular=1.0, duration=2.0)
        env.common_step_counter = env.max_episode_length
        logged = term(env, torch.tensor([0, 1]))
        self.assertAlmostEqual(logged["linear_tracking"], 0.1)
        self.assertEqual(env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x, (-0.6, 0.8))

    def test_expansion_is_bounded_and_angular_can_expand_independently(self):
        env = make_env()
        term = self.make_term(env)
        complete_episodes(env, [0, 1], linear=0.7, angular=0.9)
        env.common_step_counter += env.max_episode_length
        term(env, torch.tensor([0, 1]))
        ranges = env.command_manager.get_term("base_velocity").cfg.ranges
        self.assertEqual(ranges.lin_vel_x, (-0.6, 0.8))
        self.assertAlmostEqual(ranges.ang_vel_z[1], 1.3)
        for _ in range(12):
            complete_episodes(env, [0, 1])
            env.common_step_counter += env.max_episode_length
            term(env, torch.tensor([0, 1]))
        self.assertEqual(ranges.lin_vel_x, (-1.0, 2.0))
        self.assertEqual(ranges.ang_vel_z, (-1.5, 1.5))

    def test_checkpoint_restores_ranges_and_remaining_update_window(self):
        env = make_env()
        term = self.make_term(env)
        complete_episodes(env, [0, 1])
        env.common_step_counter = 1000
        term(env, torch.tensor([0, 1]))
        complete_episodes(env, [2, 3], linear=0.7, angular=0.6)
        env.common_step_counter = 1400
        term(env, torch.tensor([2, 3]))
        saved = term.state_dict()
        resumed_env = make_env()
        resumed = self.make_term(resumed_env)
        resumed.load_state_dict(saved)
        resumed_ranges = resumed_env.command_manager.get_term("base_velocity").cfg.ranges
        self.assertEqual(resumed_ranges.lin_vel_x, env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x)
        resumed(resumed_env, torch.arange(4))
        complete_episodes(resumed_env, [0, 1], linear=0.9, angular=0.9)
        resumed_env.common_step_counter = 600
        logged = resumed(resumed_env, torch.tensor([0, 1]))
        self.assertAlmostEqual(logged["linear_tracking"], 0.8)
        self.assertEqual(resumed_ranges.lin_vel_x, saved["ranges"]["lin_vel_x"])

    def test_resume_can_keep_new_yaw_envelope_while_restoring_linear_progress(self):
        env = make_env()
        term = self.make_term(env)
        saved = term.state_dict()
        saved['ranges'] = {'lin_vel_x': (-1., 1.2), 'ang_vel_z': (-1.5, 1.5)}
        term.cfg.params.update(max_range_yaw=(-2., 2.), restore_yaw_range=False)
        env.command_manager.get_term('base_velocity').cfg.ranges.ang_vel_z = (-2., 2.)
        term.load_state_dict(saved)
        ranges = env.command_manager.get_term('base_velocity').cfg.ranges
        self.assertEqual(ranges.ang_vel_z, (-2., 2.))
        self.assertEqual(ranges.lin_vel_x, (-1., 1.2))
        term(env, torch.arange(4), max_range_yaw=(-2., 2.), restore_yaw_range=False)

    def test_amp_runner_round_trips_curriculum_with_or_without_optimizer_restore(self):
        from gogo_learn.dreamwaq.amp_rsl_rl import DreamWaQAMPOnPolicyRunner

        env = make_env()
        term = self.make_term(env)
        complete_episodes(env, [0, 1])
        env.common_step_counter = 1000
        term(env, torch.tensor([0, 1]))
        env.curriculum_manager = SimpleNamespace(cfg=SimpleNamespace(
            command_velocity=SimpleNamespace(func=term)))
        policy = torch.nn.Linear(3, 1)
        runner = DreamWaQAMPOnPolicyRunner.__new__(DreamWaQAMPOnPolicyRunner)
        runner.env = SimpleNamespace(unwrapped=env)
        runner.alg = SimpleNamespace(
            amp_enabled=True,
            policy=policy, optimizer=torch.optim.Adam(policy.parameters()),
            amp_manifest_sha256="test", amp_state_dict=lambda: {"amp_manifest_sha256": "test"},
        )
        runner.current_learning_iteration = 7
        runner.writer = None
        runner.disable_logs = True
        runner.logger_type = "tensorboard"
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "GOGO_AMP_RESET_DISCRIMINATOR": "0", "GOGO_AMP_RESET_ON_MANIFEST_CHANGE": "0",
        }):
            path = str(Path(directory) / "model_7.pt")
            runner.save(path)
            saved = torch.load(path, weights_only=False)
            self.assertIn("command_curriculum_state", saved)
            for load_optimizer in (True, False):
                with self.subTest(load_optimizer=load_optimizer):
                    env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x = (-0.6, 0.8)
                    runner.load(path, load_optimizer=load_optimizer)
                    ranges = env.command_manager.get_term("base_velocity").cfg.ranges
                    self.assertEqual(ranges.lin_vel_x, saved["command_curriculum_state"]["ranges"]["lin_vel_x"])
            saved.pop("command_curriculum_state")
            torch.save(saved, path)
            env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x = (-0.6, 0.8)
            runner.load(path, load_optimizer=False)
            self.assertEqual(env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x, (-0.6, 0.8))


if __name__ == "__main__":
    unittest.main()
