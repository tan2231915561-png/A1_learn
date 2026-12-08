"""Existing solid stair meshes with one sampled tread depth per terrain tile."""
from __future__ import annotations

import numpy as np
from isaaclab.terrains.trimesh import mesh_terrains
from isaaclab.terrains.trimesh.mesh_terrains_cfg import (
    MeshInvertedPyramidStairsTerrainCfg,
    MeshPyramidStairsTerrainCfg,
)
from isaaclab.utils import configclass


def _sample_tread(cfg):
    low, high = cfg.step_width_range
    if not (np.isfinite(low) and np.isfinite(high) and 0 < low <= high):
        raise ValueError('step_width_range must be finite, positive and ordered')
    # Keep sampling independent of difficulty; only the existing riser height
    # follows the curriculum. Never mutate a config reused for other tiles.
    return cfg.replace(step_width=float(np.random.uniform(low, high)))


def variable_tread_pyramid_stairs(difficulty, cfg):
    return mesh_terrains.pyramid_stairs_terrain(difficulty, _sample_tread(cfg))


def variable_tread_inverted_pyramid_stairs(difficulty, cfg):
    return mesh_terrains.inverted_pyramid_stairs_terrain(difficulty, _sample_tread(cfg))


@configclass
class MeshVariableTreadPyramidStairsTerrainCfg(MeshPyramidStairsTerrainCfg):
    """Center-to-edge descent, with a uniform depth within each tile."""

    function = variable_tread_pyramid_stairs
    step_width_range: tuple[float, float] = (0.20, 0.40)


@configclass
class MeshVariableTreadInvertedPyramidStairsTerrainCfg(MeshInvertedPyramidStairsTerrainCfg):
    """Center-to-edge ascent, with a uniform depth within each tile."""

    function = variable_tread_inverted_pyramid_stairs
    step_width_range: tuple[float, float] = (0.20, 0.40)
