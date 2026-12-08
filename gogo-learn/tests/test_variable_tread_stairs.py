"""Geometry and continuation contracts for per-tile variable stair treads."""
import importlib
import os
from unittest.mock import patch

from tests.pace_test_app import simulation_app  # noqa: F401
import gymnasium as gym
import numpy as np
import pytest
import isaaclab_ext.a1_locomotion  # noqa: F401
from isaaclab_ext.a1_locomotion.bounded_rough_env_cfg import (
    GogoA1PaceDreamWaQAMPBoundedRoughEnvCfg,
    GogoA1PaceDreamWaQAMPBoundedRoughPlayEnvCfg,
)
from isaaclab.terrains.trimesh import mesh_terrains


def column_families(generator):
    names = list(generator.sub_terrains)
    proportions = np.array([c.proportion for c in generator.sub_terrains.values()])
    cumulative = np.cumsum(proportions / proportions.sum())
    return [names[np.flatnonzero(i / generator.num_cols + .001 < cumulative)[0]].replace('_variable', '')
            for i in range(generator.num_cols)]


@pytest.mark.parametrize('task,parent', [
    ('Gogo-A1-PACE-DreamWaQ-AMP-Terrain-VariableTread-v0', GogoA1PaceDreamWaQAMPBoundedRoughEnvCfg),
    ('Gogo-A1-PACE-DreamWaQ-AMP-VariableTread-Play-v0', GogoA1PaceDreamWaQAMPBoundedRoughPlayEnvCfg),
])
def test_new_tasks_preserve_all_but_stair_split(task, parent):
    assert task in gym.registry
    module, name = gym.spec(task).kwargs['env_cfg_entry_point'].split(':')
    cls = getattr(importlib.import_module(module), name)
    with patch.dict(os.environ, {'GOGO_TERRAIN_FLAT_RATIO': '.25', 'GOGO_TERRAIN_NUM_COLS': '200'}):
        before, after = parent(), cls()
    old_gen = before.scene.terrain.terrain_generator
    new_gen = after.scene.terrain.terrain_generator
    for family in ('pyramid_stairs', 'pyramid_stairs_inv'):
        old, fixed, variable = old_gen.sub_terrains[family], new_gen.sub_terrains[family], new_gen.sub_terrains[family + '_variable']
        assert fixed.proportion == pytest.approx(old.proportion * .7)
        assert variable.proportion == pytest.approx(old.proportion * .3)
        assert variable.step_width_range == (.2, .4)
        for key in ('step_height_range', 'border_width', 'platform_width', 'holes', 'size'):
            assert getattr(variable, key) == getattr(old, key)
    assert column_families(old_gen) == column_families(new_gen)
    old_cfg, new_cfg = before.to_dict(), after.to_dict()
    for cfg in (old_cfg, new_cfg):
        terrains = cfg['scene']['terrain']['terrain_generator']['sub_terrains']
        for family in list(terrains):
            if family.startswith('pyramid_stairs'):
                terrains.pop(family)
    assert old_cfg == new_cfg


@pytest.mark.parametrize('inverted', [False, True])
@pytest.mark.parametrize('depth', [.2, .3, .4])
@pytest.mark.parametrize('difficulty', [0., .5, 1.])
def test_geometry_matches_installed_stairs_at_sampled_depth(inverted, depth, difficulty):
    module = importlib.import_module('isaaclab_ext.a1_locomotion.variable_tread_terrain')
    cls = module.MeshVariableTreadInvertedPyramidStairsTerrainCfg if inverted else module.MeshVariableTreadPyramidStairsTerrainCfg
    reference = mesh_terrains.inverted_pyramid_stairs_terrain if inverted else mesh_terrains.pyramid_stairs_terrain
    cfg = cls(size=(8., 8.), border_width=1., platform_width=3., step_height_range=(.05, .23), step_width=.3)
    with patch.object(np.random, 'uniform', return_value=depth) as sample:
        meshes, origin = cfg.function(difficulty, cfg)
    sample.assert_called_once_with(.2, .4)
    expected, expected_origin = reference(difficulty, cfg.replace(step_width=depth))
    np.testing.assert_allclose(origin, expected_origin)
    assert cfg.step_width == .3, 'Sampling must not mutate reusable config'
    assert len(meshes) == len(expected)
    for actual, ref in zip(meshes, expected):
        np.testing.assert_allclose(actual.vertices, ref.vertices)
        assert actual.is_watertight and actual.is_winding_consistent
        assert np.isfinite(actual.vertices).all() and actual.volume > 0
    # Adjacent top surfaces keep exactly the old curriculum's rise.
    tops = np.unique(np.round(np.concatenate([m.vertices[:, 2] for m in meshes]), 9))
    positive_steps = np.diff(tops)
    assert positive_steps.min() == pytest.approx(.05 + difficulty * .18)


def test_seeded_sampling_varies_between_tiles():
    module = importlib.import_module('isaaclab_ext.a1_locomotion.variable_tread_terrain')
    cfg = module.MeshVariableTreadPyramidStairsTerrainCfg(size=(8., 8.), platform_width=3., step_height_range=(.05, .23), step_width=.3)
    state = np.random.get_state()
    try:
        np.random.seed(42)
        first = cfg.function(.5, cfg)[0][0].vertices.copy()
        second = cfg.function(.5, cfg)[0][0].vertices.copy()
        np.random.seed(42)
        repeated = cfg.function(.5, cfg)[0][0].vertices.copy()
        np.testing.assert_array_equal(first, repeated)
        assert not np.array_equal(first, second)
    finally:
        np.random.set_state(state)
