"""Continuation tasks with bounded rough terrain in both training and play."""

from isaaclab.utils import configclass

from .curriculum_rough_terrain import HfCurriculumRoughTerrainCfg
from .pace_dreamwaq_amp_env_cfg import (
    GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg,
    GogoA1PaceDreamWaQAMPContinuationPlayEnvCfg,
)


def _apply_bounded_rough(cfg) -> None:
    generator = cfg.scene.terrain.terrain_generator
    previous = generator.sub_terrains["random_rough"]
    generator.sub_terrains["random_rough"] = HfCurriculumRoughTerrainCfg(
        proportion=previous.proportion,
        size=previous.size,
        border_width=previous.border_width,
        horizontal_scale=previous.horizontal_scale,
        vertical_scale=previous.vertical_scale,
        slope_threshold=previous.slope_threshold,
    )


@configclass
class GogoA1PaceDreamWaQAMPBoundedRoughEnvCfg(GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg):
    """Keep the continuation contract and replace only the rough height field."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_bounded_rough(self)


@configclass
class GogoA1PaceDreamWaQAMPBoundedRoughPlayEnvCfg(GogoA1PaceDreamWaQAMPContinuationPlayEnvCfg):
    """Use the same bounded rough definition for checkpoint inference."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_bounded_rough(self)
