"""IsaacLab adapter for bounded, difficulty-dependent rough terrain."""

from __future__ import annotations

import numpy as np
from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass

from gogo_learn.dreamwaq.rough_terrain import curriculum_rough_height_field


@height_field_to_mesh
def curriculum_rough_terrain(difficulty: float, cfg: HfCurriculumRoughTerrainCfg) -> np.ndarray:
    """Generate the interior; IsaacLab supplies the border, mesh and origin."""
    return curriculum_rough_height_field(
        difficulty,
        size=cfg.size,
        horizontal_scale=cfg.horizontal_scale,
        vertical_scale=cfg.vertical_scale,
        amplitude_range=cfg.amplitude_range,
        downsampled_scale=cfg.downsampled_scale,
    )


@configclass
class HfCurriculumRoughTerrainCfg(HfTerrainBaseCfg):
    """Signed roughness using inherited terrain dimensions and mesh settings."""

    function = curriculum_rough_terrain

    amplitude_range: tuple[float, float] = (0.01, 0.05)
    """Absolute height limits (meters) at difficulty zero and one, interpolated linearly."""

    downsampled_scale: float = 0.2
    """Coarse random sample spacing in meters; must be at least horizontal_scale."""
