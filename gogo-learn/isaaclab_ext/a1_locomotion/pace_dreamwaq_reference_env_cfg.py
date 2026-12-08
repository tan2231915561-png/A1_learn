"""Reference-compatible pure DreamWaQ task for the PACE A1 port.

This task intentionally follows the public DreamWaQ command, terrain and
reward structure. AMP and the project's manual hip-style penalties are not
part of this baseline.
"""

from __future__ import annotations

import math

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.terrains.trimesh import MeshPlaneTerrainCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as velocity_mdp

from .pace_dreamwaq_minimal_env_cfg import (
    GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg,
)
from . import mdp as gogo_mdp


@configclass
class GogoA1DreamWaQReferenceObservationsCfg:
    """公开 DreamWaQ 的六帧 Actor 与三帧 Critic 观测合同。"""

    @configclass
    class PolicyCfg(ObsGroup):
        velocity_commands = ObsTerm(
            func=velocity_mdp.generated_commands,
            params={"command_name": "base_velocity"},
            scale=(2.0, 2.0, 0.25),
        )
        base_ang_vel = ObsTerm(
            func=velocity_mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            scale=0.25,
        )
        projected_gravity = ObsTerm(
            func=velocity_mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        joint_pos = ObsTerm(
            func=velocity_mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.02, n_max=0.02),
        )
        joint_vel = ObsTerm(
            func=velocity_mdp.joint_vel_rel,
            noise=Unoise(n_min=-1.5, n_max=1.5),
            scale=0.05,
        )
        actions = ObsTerm(func=velocity_mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 6
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        height_scan = ObsTerm(
            func=velocity_mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
            scale=5.0,
        )
        base_lin_vel = ObsTerm(func=velocity_mdp.base_lin_vel, scale=2.0)
        velocity_commands = ObsTerm(
            func=velocity_mdp.generated_commands,
            params={"command_name": "base_velocity"},
            scale=(2.0, 2.0, 0.25),
        )
        base_ang_vel = ObsTerm(func=velocity_mdp.base_ang_vel, scale=0.25)
        projected_gravity = ObsTerm(func=velocity_mdp.projected_gravity)
        joint_pos = ObsTerm(func=velocity_mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=velocity_mdp.joint_vel_rel, scale=0.05)
        actions = ObsTerm(func=velocity_mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 3
            self.flatten_history_dim = True

    @configclass
    class VelocityTargetCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=velocity_mdp.base_lin_vel)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    velocity_target: VelocityTargetCfg = VelocityTargetCfg()


@configclass
class GogoA1PaceDreamWaQReferenceEnvCfg(GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg):
    """Pure DreamWaQ baseline matching the public task semantics."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations = GogoA1DreamWaQReferenceObservationsCfg()

        command = self.commands.base_velocity
        command.class_type = UniformVelocityCommand
        command.heading_command = True
        command.rel_heading_envs = 1.0
        command.rel_standing_envs = 0.02
        command.resampling_time_range = (10.0, 10.0)
        command.ranges.lin_vel_x = (-1.0, 1.0)
        command.ranges.lin_vel_y = (-1.0, 1.0)
        command.ranges.ang_vel_z = (-1.0, 1.0)
        command.ranges.heading = (-math.pi, math.pi)

        # Match the public Go2 DreamWaQ reward scales.  Terms that are not
        # available in Isaac Lab's A1 manager remain disabled by the whitelist
        # in the parent paper-reward contract.
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.5
        self.rewards.track_ang_vel_z_exp.weight = 0.75
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.5
        self.rewards.lin_vel_z_l2.weight = -1.0
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.flat_orientation_l2.weight = -0.2
        self.rewards.base_height_l2.weight = -5.0
        self.rewards.base_height_l2.params["target_height"] = 0.40
        self.rewards.dof_torques_l2 = RewTerm(func=velocity_mdp.joint_torques_l2, weight=-1.0e-4)
        self.rewards.dof_acc_l2.func = gogo_mdp.dreamwaq_joint_acc_l2
        self.rewards.dof_acc_l2.weight = -2.5e-7
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.dof_pos_limits = RewTerm(func=velocity_mdp.joint_pos_limits, weight=-2.0)
        self.rewards.action_smoothness.weight = -0.01
        self.rewards.dreamwaq_foot_clearance.weight = -0.5
        self.rewards.dreamwaq_foot_clearance.func = gogo_mdp.dreamwaq_foot_clearance_body_frame
        self.rewards.dreamwaq_foot_clearance.params.pop("sensor_cfg", None)
        self.rewards.dreamwaq_foot_clearance.params["desired_clearance"] = -0.20
        foot_cfg = SceneEntityCfg(
            "robot",
            body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
            preserve_order=True,
        )
        self.rewards.dreamwaq_foot_clearance.params["asset_cfg"] = foot_cfg
        self.rewards.stumble = RewTerm(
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
        self.rewards.joint_power = None
        self.rewards.power_distribution = None
        self.rewards.undesired_contacts = RewTerm(
            func=velocity_mdp.undesired_contacts,
            weight=-1.0,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces",
                    body_names=["trunk", ".*_hip", ".*_thigh", ".*_calf"],
                ),
                "threshold": 1.0,
            },
        )

        terrain_generator = ROUGH_TERRAINS_CFG.copy()
        proportions = {
            "pyramid_stairs": 0.10,
            "pyramid_stairs_inv": 0.10,
            "boxes": 0.25,
            "random_rough": 0.25,
            "hf_pyramid_slope": 0.05,
            "hf_pyramid_slope_inv": 0.05,
        }
        for name, proportion in proportions.items():
            terrain_generator.sub_terrains[name].proportion = proportion
        terrain_generator.sub_terrains["flat"] = MeshPlaneTerrainCfg(proportion=0.20)
        terrain_generator.num_rows = 10
        terrain_generator.num_cols = 20
        terrain_generator.curriculum = True
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = terrain_generator
        self.scene.terrain.max_init_terrain_level = 1
        self.curriculum.terrain_levels = CurrTerm(func=gogo_mdp.terrain_levels_vel_public_init_guard)

        self.rewards.hip_joint_deviation = None
        self.rewards.standing_hip_joint_deviation = None


@configclass
class GogoA1PaceDreamWaQReferenceTaskWeightedEnvCfg(GogoA1PaceDreamWaQReferenceEnvCfg):
    """A/B 组：仅提高速度跟踪和姿态保持权重，其他合同不变。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = 2.0
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.flat_orientation_l2.weight = -0.35


@configclass
class GogoA1PaceDreamWaQReferenceTaskWeightedPlayEnvCfg(GogoA1PaceDreamWaQReferenceTaskWeightedEnvCfg):
    """A/B 组的无随机化评估环境。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.terrain_generator.curriculum = False
        self.curriculum.terrain_levels = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.actuator_gains = None
        self.events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
        self.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        if getattr(self.events, "base_com", None) is not None:
            self.events.base_com = None


@configclass
class GogoA1PaceDreamWaQReferenceVelocityWeightedEnvCfg(GogoA1PaceDreamWaQReferenceEnvCfg):
    """A/B 组：只提高线速度和角速度跟踪权重。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = 2.0
        self.rewards.track_ang_vel_z_exp.weight = 1.0


@configclass
class GogoA1PaceDreamWaQReferenceInit0EnvCfg(GogoA1PaceDreamWaQReferenceEnvCfg):
    """严格 Reference 的最低初始地形等级诊断组。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0


@configclass
class GogoA1PaceDreamWaQReferencePlayEnvCfg(GogoA1PaceDreamWaQReferenceEnvCfg):
    """Fixed terrain observation configuration for reference baseline play."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.terrain_generator.curriculum = False
        self.curriculum.terrain_levels = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.actuator_gains = None
        self.events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
        self.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        if getattr(self.events, "base_com", None) is not None:
            self.events.base_com = None
