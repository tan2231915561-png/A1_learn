from __future__ import annotations

from dataclasses import MISSING

import numpy as np
import trimesh
from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass


def forward_stairs_terrain(
    difficulty: float, cfg: MeshForwardStairsTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a climbable staircase that rises along +x."""
    step_height = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])
    width = cfg.size[1] if cfg.width is None else min(cfg.width, cfg.size[1])
    y_center = cfg.size[1] * 0.5

    usable_length = cfg.approach_length + cfg.num_steps * cfg.step_depth + cfg.top_platform_length
    if usable_length > cfg.size[0]:
        raise ValueError(
            "Forward stairs terrain is longer than the configured sub-terrain size: "
            f"{usable_length:.3f}m > {cfg.size[0]:.3f}m."
        )

    start_x = 0.5 * (cfg.size[0] - usable_length)
    meshes: list[trimesh.Trimesh] = []

    def add_box(x_min: float, x_max: float, top_z: float) -> None:
        length = max(x_max - x_min, 1.0e-3)
        height = cfg.floor_thickness + top_z
        center = (
            0.5 * (x_min + x_max),
            y_center,
            top_z - 0.5 * height,
        )
        dims = (length, width, height)
        meshes.append(trimesh.creation.box(dims, trimesh.transformations.translation_matrix(center)))

    approach_end = start_x + cfg.approach_length
    add_box(start_x, approach_end, 0.0)

    for step_idx in range(cfg.num_steps):
        x_min = approach_end + step_idx * cfg.step_depth
        x_max = x_min + cfg.step_depth
        add_box(x_min, x_max, (step_idx + 1) * step_height)

    top_start = approach_end + cfg.num_steps * cfg.step_depth
    add_box(top_start, top_start + cfg.top_platform_length, cfg.num_steps * step_height)

    # Fill the unused margins with ground-height slabs so every env origin still has nearby support.
    if start_x > 0.0:
        add_box(0.0, start_x, 0.0)
    remaining = cfg.size[0] - (top_start + cfg.top_platform_length)
    if remaining > 0.0:
        add_box(top_start + cfg.top_platform_length, cfg.size[0], cfg.num_steps * step_height)

    origin_x = start_x + 0.5 * cfg.approach_length if cfg.origin_x is None else cfg.origin_x
    origin = np.array([origin_x, y_center, 0.0])
    return meshes, origin


@configclass
class MeshForwardStairsTerrainCfg(SubTerrainBaseCfg):
    """Single-direction stairs with a flat approach and top platform."""

    function = forward_stairs_terrain

    step_height_range: tuple[float, float] = MISSING
    """Minimum and maximum per-step height in meters."""

    step_depth: float = MISSING
    """Depth of each step tread along the +x direction."""

    num_steps: int = 3
    """Number of steps to climb."""

    approach_length: float = 1.5
    """Flat region before the first riser."""

    top_platform_length: float = 1.5
    """Flat region after the last riser."""

    width: float | None = None
    """Optional stair width along y. Defaults to the full sub-terrain width."""

    floor_thickness: float = 1.0
    """Thickness of the collision boxes extending below each tread."""

    origin_x: float | None = None
    """Spawn x coordinate in local terrain coordinates. Defaults to midway in the approach region."""
