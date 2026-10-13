from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


def load_curriculum():
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "isaaclab_ext/a1_locomotion/mdp.py").read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "terrain_levels_vel_public_init_guard")
    namespace = {"torch": torch, "SceneEntityCfg": lambda name: SimpleNamespace(name=name)}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "mdp.py", "exec"), namespace)
    return namespace[function.name]


def make_env():
    levels = torch.tensor([2, 2])
    updates = []
    def update(ids, up, down):
        levels[ids] += up.long() - down.long()
        updates.append((up.clone(), down.clone()))
    terrain = SimpleNamespace(terrain_levels=levels, terrain_origins=torch.zeros(1),
                              cfg=SimpleNamespace(terrain_generator=SimpleNamespace(size=(8, 8))),
                              update_env_origins=update)
    class Scene(dict):
        pass
    scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[5., 0., .3]] * 2))))
    scene.terrain = terrain
    scene.env_origins = torch.zeros(2, 3)
    env = SimpleNamespace(scene=scene, device="cpu", episode_length_buf=torch.zeros(2, dtype=torch.long),
                          command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[.4, 0., 0.]] * 2)))
    return env, updates


class TerrainResetSafetyTest(unittest.TestCase):
    def test_repeated_pre_step_resets_do_not_need_termination_buffers(self):
        env, updates = make_env()
        curriculum = load_curriculum()
        curriculum(env, torch.arange(2))
        curriculum(env, torch.arange(2))
        torch.testing.assert_close(env.scene.terrain.terrain_levels, torch.tensor([2, 2]))
        self.assertEqual(updates, [])

    def test_zero_length_episode_does_not_apply_stale_termination_flags(self):
        env, _ = make_env()
        env._gogo_public_like_terrain_curriculum_started = True
        env.reset_terminated = torch.tensor([False, True])
        env.reset_time_outs = torch.tensor([True, False])
        load_curriculum()(env, torch.arange(2))
        torch.testing.assert_close(env.scene.terrain.terrain_levels, torch.tensor([2, 2]))

    def test_actual_completed_episodes_still_upgrade_and_downgrade(self):
        env, _ = make_env()
        env._gogo_public_like_terrain_curriculum_started = True
        env.episode_length_buf[:] = 20
        env.reset_terminated = torch.tensor([False, True])
        env.reset_time_outs = torch.tensor([True, False])
        load_curriculum()(env, torch.arange(2))
        torch.testing.assert_close(env.scene.terrain.terrain_levels, torch.tensor([3, 1]))


if __name__ == "__main__":
    unittest.main()
