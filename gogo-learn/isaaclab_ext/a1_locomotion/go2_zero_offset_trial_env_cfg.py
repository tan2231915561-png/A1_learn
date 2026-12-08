"""Opt-in GO2 zero-offset and foot-clearance trial; retain PACE motor dynamics."""

from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass

from gogo_learn.dreamwaq.amp_reward_config import apply_reward_profile
from . import mdp
from .go2_motor_zero_offset import randomize_go2_motor_zero_offset
from .terrain_recovery_env_cfg import GogoA1PaceDreamWaQAMPTerrainRecoveryEnvCfg


@configclass
class GogoA1DreamWaQAMPGo2ZeroOffsetEnvCfg(GogoA1PaceDreamWaQAMPTerrainRecoveryEnvCfg):
    motor_zero_offset_contract: str = "go2_startup_uniform_pm0035_v1"

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.spawn.articulation_props.enabled_self_collisions = True
        self.scene.robot.actuators["base_legs"].encoder_bias = 0.0
        self.pace_encoder_bias_max_abs_rad = 0.0
        self.events.motor_zero_offset = EventTermCfg(
            func=randomize_go2_motor_zero_offset,
            mode="startup",
            params={"offset_range": (-0.035, 0.035)},
        )
        apply_reward_profile(self, "flat_go2_calibrated")
        self.rewards.base_height_l2.func = mdp.finite_base_height_l1


@configclass
class GogoA1DreamWaQAMPGo2ZeroOffsetPlayEnvCfg(GogoA1DreamWaQAMPGo2ZeroOffsetEnvCfg):
    """Nominal zero-offset motor for deterministic evaluation of trial policies."""

    def __post_init__(self):
        super().__post_init__()
        self.events.motor_zero_offset = None
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        self.amp_expert_state_initialization = False
        self.events.push_robot = None
        self.events.base_external_force_torque = None
        self.curriculum.terrain_levels = None
        self.curriculum.command_velocity = None
        self.commands.base_velocity.class_type = UniformVelocityCommand
