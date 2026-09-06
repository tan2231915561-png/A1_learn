"""参考 IsaacGym DreamWaQ+AMP 的 A1 任务配置。"""

from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from . import mdp as gogo_mdp
from .env_cfg import GogoA1DreamWaQObservationsCfg
from .pace_dreamwaq_mixed_terrain_env_cfg import (
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3EnvCfg,
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PlayEnvCfg,
)
from .pace_dreamwaq_reference_env_cfg import (
    GogoA1DreamWaQReferenceObservationsCfg,
    GogoA1PaceDreamWaQReferenceEnvCfg,
    GogoA1PaceDreamWaQReferencePlayEnvCfg,
)


AMP_JOINT_ORDER = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)


@configclass
class A1DreamWaQAMPObservationsCfg(GogoA1DreamWaQReferenceObservationsCfg):
    """附加 AMP 状态组；它不进入 Actor/Critic 输入。"""

    @configclass
    class AMPStateCfg(ObsGroup):
        # 顺序必须与 reference AMPLoader 完全一致：12 + 3 + 3 + 12 + 1。
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=AMP_JOINT_ORDER, preserve_order=True)},
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_vel = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=AMP_JOINT_ORDER, preserve_order=True)},
        )
        base_height = ObsTerm(
            func=gogo_mdp.amp_base_height,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    amp_state: AMPStateCfg = AMPStateCfg()


@configclass
class GogoA1PaceDreamWaQAMPEnvCfg(GogoA1PaceDreamWaQReferenceEnvCfg):
    """参考任务的训练配置，初始地形等级上限遵循 IsaacGym 的 5。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations = A1DreamWaQAMPObservationsCfg()
        # Reference AMP 使用 10 行地形并从 0..5 采样初始等级；课程仍可继续升降级。
        self.scene.terrain.max_init_terrain_level = 5


@configclass
class GogoA1PaceDreamWaQAMPPlayEnvCfg(GogoA1PaceDreamWaQReferencePlayEnvCfg):
    """AMP 的固定条件评估配置。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations = A1DreamWaQAMPObservationsCfg()
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False


@configclass
class A1DreamWaQAMPContinuationObservationsCfg(GogoA1DreamWaQObservationsCfg):
    """保持既有 MixedTerrain DreamWaQ 的 225/235 观测，只增加 31D AMP 组。"""

    @configclass
    class AMPStateCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=AMP_JOINT_ORDER, preserve_order=True)},
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_vel = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=AMP_JOINT_ORDER, preserve_order=True)},
        )
        base_height = ObsTerm(
            func=gogo_mdp.amp_base_height,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    amp_state: AMPStateCfg = AMPStateCfg()


@configclass
class GogoA1PaceDreamWaQAMPContinuationEnvCfg(
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3EnvCfg
):
    """默认 AMP 训练任务：从已验证的 A1 MixedTerrain DreamWaQ 网络继续训练。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations = A1DreamWaQAMPContinuationObservationsCfg()
        self.scene.terrain.max_init_terrain_level = 3


@configclass
class GogoA1PaceDreamWaQAMPContinuationPlayEnvCfg(
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PlayEnvCfg
):
    """Continuation AMP checkpoint 的固定条件推理环境。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations = A1DreamWaQAMPContinuationObservationsCfg()
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False


# 显式命名的严格 Reference 诊断别名，避免与默认 continuation 任务混淆。
GogoA1PaceDreamWaQAMPReferenceEnvCfg = GogoA1PaceDreamWaQAMPEnvCfg
GogoA1PaceDreamWaQAMPReferencePlayEnvCfg = GogoA1PaceDreamWaQAMPPlayEnvCfg
