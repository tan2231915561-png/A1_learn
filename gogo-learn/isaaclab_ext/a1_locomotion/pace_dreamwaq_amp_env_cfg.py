"""DreamWaQ + AMP 门控微调环境配置。"""

from __future__ import annotations

import isaaclab.terrains as terrain_gen
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import mdp as gogo_mdp
from .env_cfg import GogoA1DreamWaQObservationsCfg
from .pace_dreamwaq_mixed_terrain_env_cfg import (
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg,
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainPlayEnvCfg,
)


AMP_JOINT_ORDER = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]
AMP_FOOT_ORDER = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


@configclass
class A1DreamWaQAMPObservationsCfg(GogoA1DreamWaQObservationsCfg):
    @configclass
    class AMPStateCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=AMP_JOINT_ORDER, preserve_order=True)},
        )
        foot_pos_body = ObsTerm(
            func=gogo_mdp.amp_foot_pos_body,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=AMP_FOOT_ORDER, preserve_order=True)},
        )
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class AMPStyleCfg(ObsGroup):
        style = ObsTerm(func=gogo_mdp.amp_style_id)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class AMPGateCfg(ObsGroup):
        gate = ObsTerm(func=gogo_mdp.amp_style_gate)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    amp_state: AMPStateCfg = AMPStateCfg()
    amp_style: AMPStyleCfg = AMPStyleCfg()
    amp_gate: AMPGateCfg = AMPGateCfg()


def _apply_amp_branch_contract(cfg) -> None:
    cfg.rewards.track_lin_vel_xy_exp.weight = 1.0
    cfg.rewards.hip_joint_deviation = None
    cfg.rewards.standing_hip_joint_deviation = None

    terrains = cfg.scene.terrain.terrain_generator.sub_terrains
    for terrain in terrains.values():
        terrain.proportion *= 0.80
    terrains["flat"] = terrain_gen.MeshPlaneTerrainCfg(proportion=0.20)


@configclass
class GogoA1PaceDreamWaQAMPEnvCfg(GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg):
    """保留混合地形能力并提供显式平地 AMP cohort。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations = A1DreamWaQAMPObservationsCfg()
        _apply_amp_branch_contract(self)
        self.scene.terrain.max_init_terrain_level = 1


@configclass
class GogoA1PaceDreamWaQAMPPlayEnvCfg(GogoA1PaceDreamWaQPaperRewardsMixedTerrainPlayEnvCfg):
    """关闭训练随机化的 AMP 固定评估环境。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations = A1DreamWaQAMPObservationsCfg()
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        _apply_amp_branch_contract(self)
