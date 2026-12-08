"""参考 IsaacGym DreamWaQ+AMP 的 A1 任务配置。"""

from __future__ import annotations

import math
import os

import torch

from pathlib import Path

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.terrains import MeshPlaneTerrainCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as velocity_mdp

from . import mdp as gogo_mdp
from .velocity_command_curriculum import VelocityTrackingCommandCurriculum
from gogo_learn.dreamwaq.contact_termination import sustained_base_contact
from gogo_learn.dreamwaq.amp_reward_config import (
    AMP_MIXED_REWARDS,
    apply_reward_profile,
    apply_reward_weights,
)
from .env_cfg import GogoA1DreamWaQObservationsCfg
from .pace_actuator_cfg import A1_PACE_JOINT_ORDER
from .pace_dreamwaq_mixed_terrain_env_cfg import (
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3EnvCfg,
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PlayEnvCfg,
    PUBLIC_DREAMWAQ_TERRAIN_PROPORTIONS,
)
from .pace_dreamwaq_reference_env_cfg import (
    GogoA1DreamWaQReferenceObservationsCfg,
    GogoA1PaceDreamWaQReferenceEnvCfg,
    GogoA1PaceDreamWaQReferencePlayEnvCfg,
)



def _apply_optional_feet_air_time(cfg) -> None:
    """Select an explicit landing-time contract; preserve older run defaults."""
    raw_weight = os.environ.get("GOGO_FEET_AIR_TIME_WEIGHT")
    if raw_weight is None:
        return
    weight = float(raw_weight)
    mode = os.environ.get("GOGO_FEET_AIR_TIME_MODE", "standard")
    if mode not in ("standard", "omnidirectional_positive"):
        raise ValueError(f"Unknown GOGO_FEET_AIR_TIME_MODE: {mode!r}")
    repaired = mode == "omnidirectional_positive"
    threshold = float(os.environ.get("GOGO_FEET_AIR_TIME_THRESHOLD", "0.20" if repaired else "0.5"))
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("GOGO_FEET_AIR_TIME_WEIGHT must be finite and non-negative")
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("GOGO_FEET_AIR_TIME_THRESHOLD must be finite and non-negative")
    func = velocity_mdp.feet_air_time
    extra = {}
    if repaired:
        from gogo_learn.dreamwaq.airtime import feet_air_time_positive
        func = feet_air_time_positive
        extra = {
            "max_air_time": float(os.environ.get("GOGO_FEET_AIR_TIME_MAX", "0.35")),
            "linear_threshold": float(os.environ.get("GOGO_FEET_AIR_TIME_LINEAR_THRESHOLD", "0.05")),
            "yaw_threshold": float(os.environ.get("GOGO_FEET_AIR_TIME_YAW_THRESHOLD", "0.10")),
        }
        if any(not math.isfinite(v) or v < 0. for v in extra.values()):
            raise ValueError("Repaired airtime parameters must be finite and non-negative")
        if extra["max_air_time"] <= threshold:
            raise ValueError("GOGO_FEET_AIR_TIME_MAX must exceed the airtime threshold")
    cfg.rewards.feet_air_time = RewTerm(
        func=func,
        weight=weight,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
                preserve_order=True,
            ),
            "threshold": threshold,
            **extra,
        },
    )
    cfg.scene.contact_forces.track_air_time = True


def _lateral_vel_y_residual_l2(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Penalize the residual between body-frame lateral velocity and command."""
    asset = env.scene[asset_cfg.name]
    command_y = env.command_manager.get_command(command_name)[:, 1]
    velocity_residual = asset.data.root_lin_vel_b[:, 1] - command_y
    return torch.square(velocity_residual)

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


def _apply_reference_flat_height_and_constraints(cfg):
    """Use the reference height error and explicit gait-safety penalties."""
    cfg.rewards.lateral_vel_penalty = RewTerm(
        func=_lateral_vel_y_residual_l2,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
        },
    )
    cfg.rewards.yaw_hold_low_speed_l2 = RewTerm(
        func=gogo_mdp.yaw_hold_low_speed_l2,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
            "linear_speed_threshold": 0.15,
            "yaw_command_threshold": 0.05,
        },
    )
    cfg.rewards.yaw_hold_no_command_l2 = RewTerm(
        func=gogo_mdp.yaw_hold_no_command_l2,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
            "yaw_command_threshold": 0.05,
        },
    )
    cfg.rewards.dof_torques_l2 = RewTerm(
        func=velocity_mdp.joint_torques_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    cfg.rewards.base_height_l2.func = gogo_mdp.reference_base_height_l1
    cfg.rewards.base_height_l2.params["target_height"] = 0.314
    cfg.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("base_height_scanner")

    foot_cfg = SceneEntityCfg(
        "robot",
        body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
        preserve_order=True,
    )
    cfg.rewards.dreamwaq_foot_clearance.func = gogo_mdp.dreamwaq_foot_clearance_body_frame
    cfg.rewards.dreamwaq_foot_clearance.params.pop("sensor_cfg", None)
    cfg.rewards.dreamwaq_foot_clearance.params["asset_cfg"] = foot_cfg
    cfg.rewards.dreamwaq_foot_clearance.params["desired_clearance"] = -0.20

    cfg.rewards.stumble = RewTerm(
        func=gogo_mdp.stumble_penalty,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
                preserve_order=True,
            ),
            "threshold_ratio": 5.0,
        },
    )
    cfg.rewards.paper_non_foot_collision = RewTerm(
        func=gogo_mdp.paper_collision_indicator,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=("trunk", ".*_hip", ".*_thigh", ".*_calf"),
            ),
            "threshold": 1.0,
        },
    )
    cfg.rewards.rear_hip_limit = RewTerm(
        func=gogo_mdp.rear_hip_limit_penalty,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["RL_hip_joint", "RR_hip_joint"],
                preserve_order=True,
            ),
            "limit": 0.4,
        },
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
    """Six policy frames, a clean current target, and the existing 31D AMP state."""

    @configclass
    class PolicyCfg(GogoA1DreamWaQObservationsCfg.PolicyCfg):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.history_length = 6

    @configclass
    class CENetTargetCfg(GogoA1DreamWaQObservationsCfg.PolicyCfg):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.history_length = 0
            self.enable_corruption = False

    @configclass
    class CriticCfg(GogoA1DreamWaQObservationsCfg.CriticCfg):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.enable_corruption = False
            for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "height_scan"):
                getattr(self, name).noise = None

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    cenet_target: CENetTargetCfg = CENetTargetCfg()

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
            params={"sensor_cfg": SceneEntityCfg("base_height_scanner")},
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
        self.rewards.dof_acc_l2.func = gogo_mdp.dreamwaq_joint_acc_l2
        self.rewards.base_height_l2.func = gogo_mdp.finite_base_height_l2
        self.rewards.base_height_l2.params["target_height"] = 0.314
        self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("base_height_scanner")
        # Option 2: expose levels 0..3 at reset while retaining the normal
        # success/failure terrain curriculum updates during training.
        self.scene.terrain.max_init_terrain_level = 3
        self.amp_expert_state_initialization = False
        self.amp_expert_state_initialization_prob = 0.85
        _apply_amp_robustness_randomization(self)
        # 更丰富的命令采样：缩短重采样时间，增加速度变化频率
        self.commands.base_velocity.resampling_time_range = (4.0, 8.0)
        # 集中奖励配置：必须在 __post_init__ 最后调用
        apply_reward_weights(self, AMP_MIXED_REWARDS)
        contact_duration = os.environ.get("GOGO_AMP_BASE_CONTACT_DURATION_S")
        if contact_duration is not None:
            duration_s = float(contact_duration)
            if not math.isfinite(duration_s) or duration_s < 0.0:
                raise ValueError("GOGO_AMP_BASE_CONTACT_DURATION_S must be finite and non-negative")
            self.terminations.base_contact.func = sustained_base_contact
            self.terminations.base_contact.params["duration_s"] = duration_s


@configclass
class GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg(GogoA1PaceDreamWaQAMPContinuationEnvCfg):
    """AMP training task on a real plane for discriminator distribution A/B tests."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.amp_expert_state_initialization = True
        self.amp_expert_state_initialization_prob = 0.85
        self.amp_expert_manifest_path = str(
            Path(__file__).resolve().parents[2]
            / "data/amp/a1_pace_mpc_actual_complete_ramps_20261008_015343/manifest.json"
        )
        # Use interval pushes rather than a permanent wrench on each episode.
        self.events.base_external_force_torque = None
        # 对齐参考 AMP_for_hardware 的命令采样范围
        cmd = self.commands.base_velocity
        cmd.heading_command = False  # 直接给角速度，不走 heading 间接转换
        cmd.ranges.lin_vel_x = (-1.0, 2.0)   # 参考范围：前进可达 2.0
        cmd.ranges.lin_vel_y = (-0.3, 0.3)   # 参考范围：横移只给 ±0.3
        cmd.ranges.ang_vel_z = (-1.5, 1.5)   # 参考范围：yaw ±1.57
        _apply_reference_flat_height_and_constraints(self)
        # 集中奖励配置：必须在 __post_init__ 最后调用
        profile_name = os.environ.get("GOGO_REWARD_PROFILE", "flat_full_task_no_height_no_clearance").strip().lower()
        apply_reward_profile(self, profile_name)
        if "std_y" in self.rewards.track_lin_vel_xy_exp.params:
            self.rewards.track_lin_vel_xy_exp.func = gogo_mdp.track_lin_vel_xy_exp_anisotropic
        if profile_name in ("flat_go2_calibrated", "flat_go2_calibrated_no_clearance"):
            self.rewards.base_height_l2.func = gogo_mdp.finite_base_height_l1
        _apply_optional_feet_air_time(self)


@configclass
class GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg(GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg):
    """Continue calibrated flat policies with rough terrain curriculum and no expert-state reset."""

    def __post_init__(self) -> None:
        super().__post_init__()
        # Expert-state initialization is reserved for the dedicated flat task.
        self.amp_expert_state_initialization = False
        generator = ROUGH_TERRAINS_CFG.copy()
        # Use one hundred columns so the 1% slope families each receive a real column.
        generator.num_cols = int(os.environ.get("GOGO_TERRAIN_NUM_COLS", "100"))
        if generator.num_cols <= 0:
            raise ValueError("GOGO_TERRAIN_NUM_COLS must be positive")
        flat_ratio = float(os.environ.get("GOGO_TERRAIN_FLAT_RATIO", "0.80"))
        if not 0.0 <= flat_ratio <= 1.0:
            raise ValueError(
                "GOGO_TERRAIN_FLAT_RATIO must be between 0 and 1, "
                f"got {flat_ratio!r}"
            )
        nonflat_ratio = 1.0 - flat_ratio
        generator.sub_terrains = {
            "flat": MeshPlaneTerrainCfg(proportion=flat_ratio),
            **{
                name: generator.sub_terrains[name]
                for name in PUBLIC_DREAMWAQ_TERRAIN_PROPORTIONS
            },
        }
        for name, proportion in PUBLIC_DREAMWAQ_TERRAIN_PROPORTIONS.items():
            generator.sub_terrains[name].proportion = nonflat_ratio * proportion
        generator.curriculum = True
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = generator
        max_init_level = int(os.environ.get("GOGO_TERRAIN_MAX_INIT_LEVEL", "3"))
        if max_init_level < 0:
            raise ValueError(
                "GOGO_TERRAIN_MAX_INIT_LEVEL must be non-negative, "
                f"got {max_init_level!r}"
            )
        self.scene.terrain.max_init_terrain_level = max_init_level
        self.curriculum.terrain_levels = CurrTerm(func=gogo_mdp.terrain_levels_vel_public_init_guard)
        self.curriculum.terrain_type_metrics = CurrTerm(func=gogo_mdp.terrain_type_metrics)
        # Match the Go2 rough-terrain command refresh cadence.
        self.commands.base_velocity.resampling_time_range = (5.0, 10.0)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.6, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.3, 0.3)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.1, 1.1)
        self.curriculum.command_velocity = CurrTerm(
            func=VelocityTrackingCommandCurriculum,
            params={"linear_threshold": 0.8, "angular_threshold": 0.85,
                    "expansion_step": 0.2, "max_range_x": (-1.0, 2.0),
                    "max_range_yaw": (-1.5, 1.5)},
        )
        # Adjacent steps must not shift the height target through the large observation scan.
        self.rewards.base_height_l2.func = gogo_mdp.finite_base_height_l2
        self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("base_height_scanner")
        profile_name = os.environ.get("GOGO_REWARD_PROFILE", "flat_go2_calibrated_no_clearance").strip().lower()
        apply_reward_profile(self, profile_name)
        if profile_name in ("flat_go2_calibrated", "flat_go2_calibrated_no_clearance"):
            self.rewards.base_height_l2.func = gogo_mdp.finite_base_height_l1
        if profile_name in ("terrain_go2_adaptive_24000", "terrain_stumble025_tracking120", "terrain_go2_tracking_no_hip", "terrain_go2_tracking_no_hip_lin120", "terrain_go2_tracking_no_hip_lin144"):
            self.scene.robot.spawn.articulation_props.enabled_self_collisions = True
            self.rewards.paper_non_foot_collision.func = gogo_mdp.non_foot_contact_count
            self.rewards.paper_non_foot_collision.params = {
                "threshold": 0.1,
                "history_length": 1,
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=(".*_thigh",)),
            }
        # Instantaneous hip posture equality is not Go2's policy mirror loss.
        # Do not constrain front/rear hip spread or asymmetric terrain support.
        self.rewards.pace_hip_abduction_symmetry = None


@configclass
class GogoA1PaceDreamWaQAMPReferenceParityEnvCfg(GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg):
    """Flat continuation-compatible environment for the reference-parity test.

    It preserves the actor/critic/CENet observation contract of continuation
    checkpoints, while using the reference command envelope and the reference
    85/15 expert-state/generic reset mixture.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.amp_expert_state_initialization = True
        self.amp_expert_state_initialization_prob = 0.85
        self.amp_expert_manifest_path = str(
            Path(__file__).resolve().parents[2]
            / "data/amp/a1_pace_mpc_actual_complete_ramps_20261008_015343/manifest.json"
        )
        command = self.commands.base_velocity
        command.heading_command = False
        command.resampling_time_range = (10.0, 10.0)
        command.ranges.lin_vel_x = (-1.0, 1.0)
        command.ranges.lin_vel_y = (-1.0, 1.0)
        command.ranges.ang_vel_z = (-1.0, 1.0)


@configclass
class GogoA1PaceDreamWaQAMPContinuationPlayEnvCfg(
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PlayEnvCfg
):
    """Continuation AMP checkpoint 的固定条件推理环境。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations = A1DreamWaQAMPContinuationObservationsCfg()
        self.rewards.dof_acc_l2.func = gogo_mdp.dreamwaq_joint_acc_l2
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        self.rewards.base_height_l2.params["target_height"] = 0.314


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
