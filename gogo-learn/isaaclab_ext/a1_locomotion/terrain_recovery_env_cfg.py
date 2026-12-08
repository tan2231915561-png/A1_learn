"""Isolated terrain recovery trial retaining the existing DreamWaQ contracts."""

from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.managers import CurriculumTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from . import mdp
from .curriculum_rough_terrain import HfCurriculumRoughTerrainCfg
from .pace_dreamwaq_amp_env_cfg import GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg
from .pace_torque_reporting import ReportedPaceDCMotor
from .terrain_traversal_command import TerrainTraversalCommand, terrain_traversal_curriculum


@configclass
class GogoA1PaceDreamWaQAMPTerrainRecoveryEnvCfg(GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg):
    terrain_recovery_contract: str = "linear_rough_traversal_v1"

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.actuators["base_legs"].class_type = ReportedPaceDCMotor
        self.scene.contact_forces.history_length = max(self.scene.contact_forces.history_length, self.decimation)
        generator = self.scene.terrain.terrain_generator
        previous = generator.sub_terrains["random_rough"]
        generator.sub_terrains["random_rough"] = HfCurriculumRoughTerrainCfg(
            proportion=previous.proportion,
            border_width=previous.border_width,
            horizontal_scale=previous.horizontal_scale,
            vertical_scale=previous.vertical_scale,
            slope_threshold=previous.slope_threshold,
        )
        self.commands.base_velocity.class_type = TerrainTraversalCommand
        self.commands.base_velocity.debug_vis = False
        self.curriculum.terrain_levels = CurriculumTermCfg(func=terrain_traversal_curriculum)
        self.rewards.paper_non_foot_collision.func = mdp.non_foot_contact_count
        self.rewards.paper_non_foot_collision.params = {
            "threshold": 0.1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["trunk", ".*_thigh", ".*_calf"]),
        }


@configclass
class GogoA1PaceDreamWaQAMPTerrainRecoveryPlayEnvCfg(GogoA1PaceDreamWaQAMPTerrainRecoveryEnvCfg):
    """Evaluate Recovery checkpoints with the same terrain and motor definitions."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        self.amp_expert_state_initialization = False
        self.events.push_robot = None
        self.events.base_external_force_torque = None
        self.curriculum.terrain_levels = None
        self.curriculum.command_velocity = None
        # Teleop supplies commands directly, without traversal episode sampling.
        self.commands.base_velocity.class_type = UniformVelocityCommand
