"""Terrain-specific speed expansion preserves command families and complex terrain."""
import ast
from collections.abc import Sequence
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import os

import torch
from isaaclab_ext.a1_locomotion.velocity_command_sampling import (
    sample_velocity_categories, _sample_nonzero_uniform,
)

ROOT = Path(__file__).resolve().parents[1]


class UniformStub:
    def __init__(self, cfg, env):
        self.cfg, self._env, self.device = cfg, env, env.device
        self.vel_command_b = torch.zeros(env.num_envs, 3)
        self.is_standing_env = torch.zeros(env.num_envs, dtype=torch.bool)
        self.is_heading_env = self.is_standing_env.clone()


def command_class():
    path = ROOT / 'isaaclab_ext/a1_locomotion/categorical_velocity_command.py'
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    scope = dict(UniformVelocityCommand=UniformStub, torch=torch, math=math,
                 Sequence=Sequence, sample_velocity_categories=sample_velocity_categories,
                 _sample_nonzero_uniform=_sample_nonzero_uniform)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope['CategoricalVelocityCommand']


def make_command(expand=True, plane=False):
    cfg = NS(ranges=NS(lin_vel_x=(-1., 1.2), lin_vel_y=(-.3, .3), ang_vel_z=(-1.5, 1.5)),
             min_abs_x=.1, min_abs_y=.08, min_abs_yaw=.12)
    if expand:
        cfg.simple_terrain_lin_vel_x = (-2., 2.)
    names = ['flat', 'pyramid_stairs', 'pyramid_stairs_variable', 'random_rough', 'boxes', 'slope']
    generator = NS(curriculum=True, num_cols=6,
                   sub_terrains={name: NS(proportion=1/6) for name in names})
    terrain = NS(cfg=NS(terrain_type='plane' if plane else 'generator', terrain_generator=generator),
                 terrain_types=torch.arange(6).repeat(1000))
    env = NS(device='cpu', num_envs=6000, scene=NS(terrain=terrain))
    return command_class()(cfg, env)


class SimpleTerrainVelocityTest(unittest.TestCase):
    def test_training_override_keeps_the_global_complex_ranges(self):
        from tests.test_amp_enable_switch import training_helpers
        cmd = make_command(False)
        cfg = NS(commands=NS(base_velocity=cmd.cfg))
        helpers = training_helpers()
        helpers['math'] = math
        with patch.dict(os.environ, {'GOGO_COMMAND_RANGE_SIMPLE_X': '-2,2'}, clear=True):
            helpers['_gogo_apply_terrain_and_command_overrides'](cfg)
        self.assertEqual(cmd.cfg.simple_terrain_lin_vel_x, (-2., 2.))
        self.assertEqual(cmd.cfg.ranges.lin_vel_x, (-1., 1.2))
        self.assertEqual(cmd.cfg.ranges.lin_vel_y, (-.3, .3))
        self.assertEqual(cmd.cfg.ranges.ang_vel_z, (-1.5, 1.5))

    def test_only_flat_and_random_rough_expand_and_command_categories_are_preserved(self):
        baseline, expanded = make_command(False), make_command()
        ids = torch.arange(6000)
        torch.manual_seed(42); baseline._resample_command(ids)
        torch.manual_seed(42); expanded._resample_command(ids)
        simple = torch.isin(expanded._env.scene.terrain.terrain_types, torch.tensor([0, 3]))
        self.assertTrue(torch.equal(baseline.vel_command_b[~simple], expanded.vel_command_b[~simple]))
        self.assertTrue(torch.equal(baseline.vel_command_b[:, 1:], expanded.vel_command_b[:, 1:]))
        self.assertTrue(torch.equal(baseline.vel_command_b == 0, expanded.vel_command_b == 0))
        self.assertTrue(torch.equal(baseline.is_standing_env, expanded.is_standing_env))
        for terrain_type in (0, 3):
            x = expanded.vel_command_b[expanded._env.scene.terrain.terrain_types == terrain_type, 0]
            self.assertGreater(float(x.max()), 1.8)
            self.assertLess(float(x.min()), -1.8)
            self.assertTrue(bool((x.abs() <= 2).all()))

    def test_partial_resample_uses_actual_environment_ids(self):
        cmd = make_command()
        cmd.vel_command_b.fill_(9)
        ids = torch.tensor([3, 9, 0, 12])
        cmd._resample_command(ids)
        untouched = torch.ones(6000, dtype=torch.bool); untouched[ids] = False
        self.assertTrue(bool((cmd.vel_command_b[untouched] == 9).all()))
        self.assertTrue(bool((cmd.vel_command_b[ids, 0].abs() <= 2).all()))

    def test_plane_supports_the_expanded_speed(self):
        cmd = make_command(plane=True)
        torch.manual_seed(42); cmd._resample_command(torch.arange(6000))
        self.assertGreater(float(cmd.vel_command_b[:, 0].max()), 1.8)
        self.assertLess(float(cmd.vel_command_b[:, 0].min()), -1.8)

    def test_bad_simple_range_fails_at_construction(self):
        cmd = make_command(False)
        for limits in ((float('nan'), 2), (-2, float('inf')), (1, 2), (-.05, .05)):
            cmd.cfg.simple_terrain_lin_vel_x = limits
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                command_class()(cmd.cfg, cmd._env)


if __name__ == '__main__':
    unittest.main()
