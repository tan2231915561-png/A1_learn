from __future__ import annotations

import ast
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from gogo_learn.dreamwaq.amp_reset import sample_expert_reset_env_ids


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_flat_terrain_mask():
    tree = ast.parse((REPO_ROOT / "isaaclab_ext/a1_locomotion/mdp.py").read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "amp_flat_terrain_mask")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "mdp.py", "exec"), namespace)
    return namespace["amp_flat_terrain_mask"]


def _load_reset_method():
    # Execute the production reset method without starting the simulator.
    tree = ast.parse((REPO_ROOT / "isaaclab_ext/a1_locomotion/envs.py").read_text(encoding="utf-8"))
    env_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DreamWaQAMPEnv")
    method = next(node for node in env_class.body if isinstance(node, ast.FunctionDef) and node.name == "_apply_flat_expert_reset")
    namespace = {
        "torch": torch,
        "sample_expert_reset_env_ids": sample_expert_reset_env_ids,
        "math_utils": SimpleNamespace(quat_apply=lambda quat, vector: vector),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), "envs.py", "exec"), namespace)
    return namespace["_apply_flat_expert_reset"]


class _Robot:
    def __init__(self, count: int, *, fail_joint_write: bool = False):
        self.root_pose = torch.full((count, 7), -999.0)
        self.root_velocity = torch.full((count, 6), -999.0)
        self.joint_pos = torch.full((count, 12), -999.0)
        self.position_target = torch.full((count, 12), -999.0)
        self.velocity_target = torch.full((count, 12), -999.0)
        self.effort_target = torch.full((count, 12), -999.0)
        self.fail_joint_write = fail_joint_write

    def write_root_pose_to_sim(self, pose, *, env_ids):
        self.root_pose[env_ids] = pose

    def write_root_velocity_to_sim(self, velocity, *, env_ids):
        self.root_velocity[env_ids] = velocity

    def write_joint_state_to_sim(self, position, velocity, *, joint_ids, env_ids):
        if self.fail_joint_write:
            raise RuntimeError("joint write failed")
        self.joint_pos[env_ids] = position

    def set_joint_position_target(self, target, *, joint_ids, env_ids):
        self.position_target[env_ids] = target

    def set_joint_velocity_target(self, target, *, joint_ids, env_ids):
        self.velocity_target[env_ids] = target

    def set_joint_effort_target(self, target, *, joint_ids, env_ids):
        self.effort_target[env_ids] = target


def _env(style_ids: torch.Tensor, *, probability: float = 1.0, fail_joint_write: bool = False):
    count = style_ids.numel()
    frame = {
        "joint_pos": torch.ones(12),
        "joint_vel": torch.zeros(12),
        "root_pos": torch.tensor([0.0, 0.0, 0.314]),
        "root_quat_xyzw": torch.tensor([0.0, 0.0, 0.0, 1.0]),
        "base_lin_vel": torch.zeros(3),
        "base_ang_vel": torch.zeros(3),
    }
    robot = _Robot(count, fail_joint_write=fail_joint_write)
    scene = {"robot": robot}
    class Scene(dict):
        pass
    scene = Scene(scene)
    scene.env_origins = torch.zeros(count, 3)
    scene.terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_type="plane", terrain_generator=None))
    return SimpleNamespace(
        device="cpu",
        num_envs=count,
        _amp_expert_reset_enabled=True,
        _amp_expert_reset_probability=probability,
        _amp_expert_reset_frames={4: [frame]},
        _amp_expert_reset_count=0,
        _amp_generic_reset_count=0,
        _amp_expert_reset_fallback_count=0,
        _amp_flat_reset_count=0,
        _amp_nonflat_reset_count=0,
        _amp_joint_ids=list(range(12)),
        command_manager=SimpleNamespace(get_command=lambda name: torch.zeros(count, 3)),
        scene=scene,
    ), robot


class ExpertResetApplicationTest(unittest.TestCase):
    def setUp(self):
        self.apply_reset = _load_reset_method()

    def _apply(self, env, style_ids):
        module = ModuleType("isaaclab_ext.a1_locomotion.mdp")
        module.amp_style_ids_from_commands = lambda commands: style_ids
        module.amp_flat_terrain_mask = _load_flat_terrain_mask()
        with patch.dict("sys.modules", {module.__name__: module}):
            self.apply_reset(env, torch.arange(style_ids.numel()))

    def test_missing_categories_receive_expert_state(self):
        styles = torch.tensor([1, 2, 3, 4, 0])
        env, robot = _env(styles)
        self._apply(env, styles)
        self.assertTrue(torch.equal(robot.joint_pos, torch.ones(5, 12)))
        self.assertTrue(torch.allclose(robot.root_pose[:, 2], torch.full((5,), 0.314)))
        self.assertEqual(env._amp_expert_reset_count, 5)
        self.assertEqual(env._amp_generic_reset_count, 0)
        self.assertEqual(env._amp_expert_reset_fallback_count, 4)

    def test_expert_reset_initializes_targets_only_for_selected_environments(self):
        styles = torch.tensor([4, 4, 4])
        env, robot = _env(styles)
        module = ModuleType("isaaclab_ext.a1_locomotion.mdp")
        module.amp_style_ids_from_commands = lambda commands: styles
        module.amp_flat_terrain_mask = _load_flat_terrain_mask()
        with patch.dict("sys.modules", {module.__name__: module}):
            self.apply_reset(env, torch.tensor([1]))
        torch.testing.assert_close(robot.position_target[1], robot.joint_pos[1])
        torch.testing.assert_close(robot.velocity_target[1], torch.zeros(12))
        torch.testing.assert_close(robot.effort_target[1], torch.zeros(12))
        for target in (robot.position_target, robot.velocity_target, robot.effort_target):
            torch.testing.assert_close(target[[0, 2]], torch.full((2, 12), -999.0))

    def test_applied_fraction_converges_to_85_percent_with_missing_categories(self):
        torch.manual_seed(42)
        styles = torch.arange(20_000) % 5
        env, robot = _env(styles, probability=0.85)
        self._apply(env, styles)
        written = int((robot.joint_pos[:, 0] == 1.0).sum())
        self.assertLess(abs(written / styles.numel() - 0.85), 0.01)
        self.assertEqual(env._amp_expert_reset_count, written)
        self.assertEqual(env._amp_generic_reset_count, styles.numel() - written)

    def test_failed_joint_write_is_not_counted_as_success(self):
        styles = torch.tensor([4])
        env, _ = _env(styles, fail_joint_write=True)
        with self.assertRaisesRegex(RuntimeError, "joint write failed"):
            self._apply(env, styles)
        self.assertEqual(env._amp_expert_reset_count, 0)

    def test_empty_global_pool_fails_instead_of_silently_skipping(self):
        styles = torch.tensor([1])
        env, _ = _env(styles)
        env._amp_expert_reset_frames = {4: []}
        with self.assertRaisesRegex(ValueError, "expert.*frames|expert.*pool"):
            self._apply(env, styles)

    @staticmethod
    def _mixed_terrain(env, columns):
        env.scene.terrain = SimpleNamespace(
            cfg=SimpleNamespace(terrain_type="generator", terrain_generator=SimpleNamespace(
                num_cols=4,
                curriculum=True,
                sub_terrains={"stairs": SimpleNamespace(proportion=0.5), "flat": SimpleNamespace(proportion=0.5)},
            )),
            terrain_types=torch.tensor(columns),
            terrain_levels=torch.zeros(env.num_envs, dtype=torch.long),
        )

    def test_mixed_reset_writes_only_flat_terrain_even_at_level_zero(self):
        styles = torch.full((4,), 4)
        env, robot = _env(styles)
        self._mixed_terrain(env, [0, 2, 1, 3])
        self._apply(env, styles)
        for state in (robot.root_pose, robot.root_velocity, robot.joint_pos,
                      robot.position_target, robot.velocity_target, robot.effort_target):
            torch.testing.assert_close(state[[0, 2]], torch.full_like(state[[0, 2]], -999.0))
        torch.testing.assert_close(robot.joint_pos[[1, 3]], torch.ones(2, 12))
        self.assertEqual(env._amp_expert_reset_count, 2)
        self.assertEqual(env._amp_generic_reset_count, 2)
        self.assertEqual(env._amp_flat_reset_count, 2)
        self.assertEqual(env._amp_nonflat_reset_count, 2)

    def test_all_rough_reset_does_not_write_any_expert_state(self):
        styles = torch.full((4,), 4)
        env, robot = _env(styles)
        self._mixed_terrain(env, [0, 1, 0, 1])
        env._amp_expert_reset_frames = {4: []}
        self._apply(env, styles)
        torch.testing.assert_close(robot.joint_pos, torch.full((4, 12), -999.0))
        self.assertEqual(env._amp_generic_reset_count, 4)

    def test_unknown_terrain_layout_fails_closed(self):
        styles = torch.full((3,), 4)
        env, robot = _env(styles)
        env.scene.terrain.cfg.terrain_type = "usd"
        self._apply(env, styles)
        torch.testing.assert_close(robot.joint_pos, torch.full((3, 12), -999.0))

    def test_randomized_generator_columns_cannot_be_used_for_flat_expert_reset(self):
        styles = torch.full((4,), 4)
        env, robot = _env(styles)
        self._mixed_terrain(env, [2, 3, 2, 3])
        env.scene.terrain.cfg.terrain_generator.curriculum = False
        self._apply(env, styles)
        torch.testing.assert_close(robot.joint_pos, torch.full((4, 12), -999.0))

    def test_85_percent_is_sampled_only_within_flat_reset_population(self):
        torch.manual_seed(42)
        styles = torch.full((20_000,), 4)
        env, robot = _env(styles, probability=0.85)
        self._mixed_terrain(env, ([0, 2] * 10_000))
        self._apply(env, styles)
        written = int((robot.joint_pos[:, 0] == 1.0).sum())
        self.assertLess(abs(written / 10_000 - 0.85), 0.01)
        torch.testing.assert_close(robot.joint_pos[::2], torch.full((10_000, 12), -999.0))
        self.assertEqual(env._amp_flat_reset_count, 10_000)
        self.assertEqual(env._amp_generic_reset_count, 20_000 - written)


if __name__ == "__main__":
    unittest.main()
