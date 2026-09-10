"""参考 IsaacGym DreamWaQ+AMP 的 A1 任务配置。"""

from __future__ import annotations

from pathlib import Path

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import EventTermCfg as EventTerm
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


def _apply_amp_robustness_randomization(cfg) -> None:
    """Enable conservative sim-to-real randomization and recovery pushes."""
    cfg.events.physics_material.params["static_friction_range"] = (0.55, 1.25)
    cfg.events.physics_material.params["dynamic_friction_range"] = (0.45, 1.10)
    cfg.events.physics_material.params["restitution_range"] = (0.0, 0.02)
    cfg.events.add_base_mass.params["mass_distribution_params"] = (-0.75, 1.50)
    cfg.events.add_base_mass.params["asset_cfg"].body_names = "trunk"
    cfg.events.base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="trunk"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.020, 0.020), "z": (-0.010, 0.010)},
        },
    )
    cfg.events.actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.90, 1.10),
            "damping_distribution_params": (0.90, 1.10),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    cfg.events.base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="trunk"),
            "force_range": (-3.0, 3.0),
            "torque_range": (-0.4, 0.4),
        },
    )
    cfg.events.push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(6.0, 10.0),
        params={"velocity_range": {"x": (-0.25, 0.25), "y": (-0.22, 0.22), "yaw": (-0.25, 0.25)}},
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
        self.scene.terrain.max_init_terrain_level = 1
        _apply_amp_robustness_randomization(self)
        self.amp_expert_state_initialization = False
        self.amp_expert_manifest_path = ""


@configclass
class GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg(GogoA1PaceDreamWaQAMPContinuationEnvCfg):
    """AMP training task on a real plane for discriminator distribution A/B tests."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.amp_expert_state_initialization = True
        self.amp_expert_manifest_path = str(
            Path(__file__).resolve().parents[2]
            / "data/amp/a1_pace_mpc_v3_actual_merged_mid_speed_20260909/manifest.json"
        )
        # strict-reference flat mode disables reset-mode external forces
        # so the robot starts from a clean expert state.
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        # 姿态保持：平地 AMP 需要比 MixedTerrain 更强的姿态约束
        self.rewards.flat_orientation_l2.weight = -0.4
        self.rewards.ang_vel_xy_l2.weight = -0.10
        # 垂直稳定性：抑制弹跳和高度波动
        self.rewards.lin_vel_z_l2.weight = -4.0
        self.rewards.base_height_l2.weight = -2.0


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


@configclass
class GogoA1PaceDreamWaQAMPContinuationFlatPlayEnvCfg(
    GogoA1PaceDreamWaQAMPContinuationPlayEnvCfg
):
    """Continuation AMP checkpoint evaluation on a real plane only."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None


# 显式命名的严格 Reference 诊断别名，避免与默认 continuation 任务混淆。
GogoA1PaceDreamWaQAMPReferenceEnvCfg = GogoA1PaceDreamWaQAMPEnvCfg
GogoA1PaceDreamWaQAMPReferencePlayEnvCfg = GogoA1PaceDreamWaQAMPPlayEnvCfg




