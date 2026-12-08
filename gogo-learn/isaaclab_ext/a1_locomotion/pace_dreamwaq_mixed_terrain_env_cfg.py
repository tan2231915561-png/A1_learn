"""PACE A1 PaperRewards 的公开 DreamWaQ 风格混合地形任务。"""

from __future__ import annotations

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as velocity_mdp

from . import mdp as gogo_mdp
from .pace_dreamwaq_minimal_env_cfg import (
    GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg,
    GogoA1PaceDreamWaQPaperRewardsFullSpeedPlayEnvCfg,
)


PUBLIC_DREAMWAQ_TERRAIN_PROPORTIONS = {
    "pyramid_stairs": 0.35,
    "pyramid_stairs_inv": 0.35,
    "boxes": 0.10,
    "random_rough": 0.10,
    "hf_pyramid_slope": 0.05,
    "hf_pyramid_slope_inv": 0.05,
}


def _apply_public_mixed_terrain(cfg, *, play: bool) -> None:
    """复用公开 rough generator，并扩大混合阶段的速度命令包络。"""

    terrain_generator = ROUGH_TERRAINS_CFG.copy()
    for name, proportion in PUBLIC_DREAMWAQ_TERRAIN_PROPORTIONS.items():
        terrain_generator.sub_terrains[name].proportion = proportion

    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = terrain_generator
    cfg.commands.base_velocity.ranges.lin_vel_x = (-0.60, 1.00)
    cfg.commands.base_velocity.ranges.lin_vel_y = (-0.40, 0.40)
    cfg.commands.base_velocity.ranges.ang_vel_z = (-1.00, 1.00)
    cfg.commands.base_velocity.resampling_time_range = (10.0, 10.0)
    cfg.rewards.track_lin_vel_xy_exp.weight = 1.25
    cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.35
    cfg.scene.robot.soft_joint_pos_limit_factor = 0.9
    cfg.rewards.dof_pos_limits = RewTerm(func=velocity_mdp.joint_pos_limits, weight=-10.0)
    hip_cfg = SceneEntityCfg("robot", joint_names=".*_hip_joint")
    cfg.rewards.hip_joint_deviation = RewTerm(
        func=gogo_mdp.moving_hip_deviation_low_terrain_l1,
        weight=-0.05,
        params={
            "asset_cfg": hip_cfg,
            "command_name": "base_velocity",
            "max_active_terrain_level": 1,
            "command_threshold": 0.05,
        },
    )
    cfg.rewards.standing_hip_joint_deviation = RewTerm(
        func=gogo_mdp.stand_still_joint_deviation_penalty,
        weight=-0.4,
        params={"asset_cfg": hip_cfg},
    )
    if play:
        terrain_generator.num_rows = 5
        terrain_generator.num_cols = 5
        terrain_generator.curriculum = False
        cfg.scene.terrain.max_init_terrain_level = None
        cfg.curriculum.terrain_levels = None
    else:
        terrain_generator.curriculum = True
        cfg.scene.terrain.max_init_terrain_level = 1
        cfg.curriculum.terrain_levels = CurrTerm(func=gogo_mdp.terrain_levels_vel_public_init_guard)


@configclass
class GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg(
    GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg
):
    """只把 PaperRewards FullSpeed 的平面替换为公开混合地形。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_public_mixed_terrain(self, play=False)


@configclass
class GogoA1PaceDreamWaQPaperRewardsMixedTerrainPlayEnvCfg(
    GogoA1PaceDreamWaQPaperRewardsFullSpeedPlayEnvCfg
):
    """关闭课程与随机化的公开混合地形观察环境。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_public_mixed_terrain(self, play=True)


@configclass
class GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3EnvCfg(
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg
):
    """混合地形训练分支：初始等级随机为 0～3，后续仍允许课程继续升降级。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        # 这里只改变初始采样上界；TerrainImporter 的最高等级仍由 10 行地形决定。
        self.scene.terrain.max_init_terrain_level = 3
        # 长训分支不使用髋关节偏移惩罚，避免其与速度/地形课程目标耦合。
        self.rewards.hip_joint_deviation = None
        self.rewards.standing_hip_joint_deviation = None


@configclass
class GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PlayEnvCfg(
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainPlayEnvCfg
):
    """InitLevel3 分支的标称可视化环境，保持 Play 侧关闭课程。"""

    def __post_init__(self) -> None:
        super().__post_init__()
