"""Separate, size-aware gogo2 tasks using the existing DreamWaQ network stack."""
import isaaclab.sim as sim_utils
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm, SceneEntityCfg, RewardTermCfg as RewTerm, TerminationTermCfg as DoneTerm
from isaaclab.sensors import patterns
from isaaclab.terrains import TerrainGeneratorCfg, HfRandomUniformTerrainCfg, MeshPlaneTerrainCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import GogoA1DreamWaQPPORunnerCfg
from .robot_cfg import GOGO2_CFG, JOINT_ORDER, JOINT_TARGET_LIMITS
from .rewards import DreamWaQRewardTerm
from gogo_learn.gogo2.dreamwaq_rewards import PAPER_WEIGHTS, ROBOT_WEIGHTS
from isaaclab_ext.a1_locomotion.mdp import trot_pair_timing_reward
from isaaclab_ext.a1_locomotion.categorical_velocity_command import CategoricalVelocityCommand
from isaaclab_ext.a1_locomotion.velocity_command_sampling import sample_velocity_categories
from gogo_learn.gogo2.supervised_dreamwaq import BASE_HEIGHT_M, REFERENCE_CAPS, ROBOT_RESET_HEIGHT_M
import os
import torch
from gogo_learn.gogo2.gait_clock import advance_reference_gait, gait_actor_input


@configclass
class Gogo2ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={'command_name': 'base_velocity'})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={'asset_cfg': SceneEntityCfg('robot', joint_names=list(JOINT_ORDER), preserve_order=True)})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={'asset_cfg': SceneEntityCfg('robot', joint_names=list(JOINT_ORDER), preserve_order=True)})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 6  # current + five past frames, 270 values
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(PolicyCfg):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        height_scan = ObsTerm(func=mdp.height_scan, params={'sensor_cfg': SceneEntityCfg('height_scanner')}, clip=(-1.0, 1.0))

        def __post_init__(self):
            super().__post_init__()
            self.history_length = 0

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Gogo2FlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    amp_enabled: bool = False
    observations: Gogo2ObservationsCfg = Gogo2ObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = GOGO2_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')
        self.scene.num_envs = 256
        self.scene.env_spacing = 1.0
        self.sim.dt = 0.002
        self.decimation = 10
        self.sim.render_interval = self.decimation
        self.scene.terrain.terrain_type = 'plane'
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.visual_material = None
        self.scene.sky_light.spawn = sim_utils.DomeLightCfg(intensity=1500.0, color=(0.8, 0.8, 0.8))
        self.scene.height_scanner.prim_path = '{ENV_REGEX_NS}/Robot/trunk'
        self.scene.height_scanner.pattern_cfg = patterns.GridPatternCfg(resolution=0.05, size=(0.5, 0.3))
        self.scene.height_scanner.update_period = self.sim.dt * self.decimation
        self.scene.contact_forces.update_period = self.sim.dt
        self.curriculum.terrain_levels = None
        self.actions.joint_pos.joint_names = list(JOINT_ORDER)
        self.actions.joint_pos.preserve_order = True
        self.actions.joint_pos.scale = 0.15
        self.actions.joint_pos.clip = JOINT_TARGET_LIMITS.copy()
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.debug_vis = False
        self.commands.base_velocity.ranges.lin_vel_x = (-0.3, 0.3)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.15, 0.15)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.6, 0.6)
        # No A1-scale mass/COM disturbances on this 1 kg training model.
        self.events.add_base_mass = None
        self.events.base_com = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.reset_robot_joints.params.update(position_range=(1.0, 1.0), velocity_range=(0.0, 0.0))
        self.events.reset_base.params.update(pose_range={'x': (0.0, 0.0), 'y': (0.0, 0.0), 'yaw': (0.0, 0.0)},
                                            velocity_range={axis: (0.0, 0.0) for axis in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')})
        # All twelve original DreamWaQ reward elements. Profiles use SI target radians.
        profile = os.environ.get('GOGO2_REWARD_PROFILE', 'robot')
        if profile not in {'paper', 'robot'}:
            raise ValueError('GOGO2_REWARD_PROFILE must be paper or robot')
        weights = PAPER_WEIGHTS if profile == 'paper' else ROBOT_WEIGHTS
        params = dict(linear_std=.5 if profile == 'paper' else .15,
                      yaw_std=.5 if profile == 'paper' else .20,
                      height_target=.10, clearance_target=.008)
        for name, weight in weights.items():
            setattr(self.rewards, name, RewTerm(func=DreamWaQRewardTerm, weight=weight,
                    params=dict(term_name=name, **params)))
        # Disable additions absent from Table I. Physical limits and fall termination remain.
        self.rewards.feet_air_time = None
        self.rewards.undesired_contacts = None
        self.rewards.dof_torques_l2 = None
        self.rewards.dof_pos_limits = None
        self.terminations.base_contact.params['sensor_cfg'].body_names = 'trunk'
        self.viewer.eye = (0.5, 0.5, 0.3)
        self.viewer.lookat = (0.0, 0.0, 0.08)


@configclass
class Gogo2RoughEnvCfg(Gogo2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = 'generator'
        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            size=(2.0, 2.0), border_width=2.0, num_rows=4, num_cols=4,
            horizontal_scale=0.025, vertical_scale=0.001, curriculum=True,
            sub_terrains={'flat': MeshPlaneTerrainCfg(proportion=0.5), 'random_rough': HfRandomUniformTerrainCfg(
                proportion=0.5, noise_range=(0.0, 0.008), noise_step=0.001,
                downsampled_scale=0.1, border_width=0.25,
            )},
        )
        self.scene.terrain.max_init_terrain_level = 0
        # Finite training map: reset before feet leave its collision/raycast mesh.
        # This is a truncation boundary, preserving value bootstrapping.
        self.terminations.terrain_out_of_bounds = DoneTerm(
            func=mdp.terrain_out_of_bounds, time_out=True, params={'distance_buffer': 0.5})


@configclass
class Gogo2RunnerCfg(GogoA1DreamWaQPPORunnerCfg):
    class_name = 'DreamWaQOnPolicyRunner'
    experiment_name = 'gogo2_dreamwaq'
    run_name = 'gogo2'
    save_interval = 25

    def __post_init__(self):
        self.policy = self.policy.copy()
        self.algorithm = self.algorithm.copy()
        self.policy.init_noise_std = 0.2
        self.policy.history_includes_current = True
        self.policy.detach_cenet_for_actor = True
        self.algorithm.adaboot = False


class Gogo2ReferenceVelocityCommand(CategoricalVelocityCommand):
    """Sample stand plus the three signed axis families in the reference."""

    def _resample_command(self, env_ids):
        command, category = sample_velocity_categories(
            len(env_ids),
            device=self.device,
            lin_vel_x=self.cfg.ranges.lin_vel_x,
            lin_vel_y=self.cfg.ranges.lin_vel_y,
            ang_vel_z=self.cfg.ranges.ang_vel_z,
            probabilities=(0.10, 0.30, 0.30, 0.30, 0.0, 0.0),
        )
        self.vel_command_b[env_ids] = command
        self.is_standing_env[env_ids] = category == 0
        self.is_heading_env[env_ids] = False

@configclass
class Gogo2SupervisedFlatEnvCfg(Gogo2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.init_state.pos = (0.0, 0.0, ROBOT_RESET_HEIGHT_M)
        command = self.commands.base_velocity
        command.class_type = Gogo2ReferenceVelocityCommand
        command.resampling_time_range = (2.0, 4.0)
        command.ranges.heading = None
        command.ranges.lin_vel_x = (-REFERENCE_CAPS[0], REFERENCE_CAPS[0])
        command.ranges.lin_vel_y = (-REFERENCE_CAPS[1], REFERENCE_CAPS[1])
        command.ranges.ang_vel_z = (-REFERENCE_CAPS[2], REFERENCE_CAPS[2])
        self.rewards.trot_pair_timing = RewTerm(
            func=trot_pair_timing_reward,
            weight=0.5,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces",
                    body_names=["FL_foot", "RR_foot", "FR_foot", "RL_foot"],
                    preserve_order=True,
                ),
                "command_threshold": 0.005,
                "contact_threshold": 0.5,
            },
        )
        for name in ROBOT_WEIGHTS:
            getattr(self.rewards, name).params.update(
                height_target=BASE_HEIGHT_M, linear_std=0.04, yaw_std=0.15
            )


@configclass
class Gogo2SupervisedRunnerCfg(Gogo2RunnerCfg):
    experiment_name = "gogo2_dreamwaq_supervised"
    run_name = ""
    critic_warmup_rollouts: int = 8
    critic_warmup_steps_per_env: int = 128


class Gogo2GaitVelocityCommand(Gogo2ReferenceVelocityCommand):
    """Track effective commands and phase at the policy rate."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.effective_command = torch.zeros_like(self.vel_command_b)
        self.phase = torch.zeros(self.num_envs, device=self.device)
        self.caps = self.effective_command.new_tensor(REFERENCE_CAPS)
        self.command_caps = self.effective_command.new_tensor(env.cfg.gait_command_caps)

    @property
    def command(self):
        return self.effective_command

    def reset(self, env_ids=None):
        index = slice(None) if env_ids is None else env_ids
        self.effective_command[index] = 0.0
        self.phase[index] = 0.0
        return super().reset(env_ids)

    def compute(self, dt):
        super().compute(dt)
        phase, command = advance_reference_gait(
            self.phase, self.effective_command, self.vel_command_b, self.caps, dt,
            command_caps=self.command_caps,
        )
        self.phase.copy_(phase)
        self.effective_command.copy_(command)


def gait_conditioning(env, expose_phase: bool):
    term = env.command_manager.get_term("base_velocity")
    return gait_actor_input(term.phase, term.command, term.caps, expose_phase=expose_phase)


@configclass
class Gogo2GaitObservationsCfg(Gogo2ObservationsCfg):
    @configclass
    class GaitCommandCfg(ObsGroup):
        command = ObsTerm(func=gait_conditioning, params={"expose_phase": True})

    gait_command: GaitCommandCfg = GaitCommandCfg()


@configclass
class Gogo2PhaseFlatEnvCfg(Gogo2SupervisedFlatEnvCfg):
    observations: Gogo2GaitObservationsCfg = Gogo2GaitObservationsCfg()
    gait_command_caps: tuple[float, float, float] = REFERENCE_CAPS

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = Gogo2GaitVelocityCommand
        if os.environ.get("GOGO2_REWARD_PROFILE", "robot") == "robot":
            for name in ROBOT_WEIGHTS:
                getattr(self.rewards, name).params["axis_tracking_scales"] = (0.04, 0.012, 0.15)


@configclass
class Gogo2ExpandedPhaseFlatEnvCfg(Gogo2PhaseFlatEnvCfg):
    gait_command_caps: tuple[float, float, float] = (0.15, 0.060, 0.625)

    def __post_init__(self):
        super().__post_init__()
        x, y, yaw = self.gait_command_caps
        ranges = self.commands.base_velocity.ranges
        ranges.lin_vel_x = (-x, x)
        ranges.lin_vel_y = (-y, y)
        ranges.ang_vel_z = (-yaw, yaw)


@configclass
class Gogo2ZeroPhaseFlatEnvCfg(Gogo2PhaseFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.gait_command.command.params["expose_phase"] = False


@configclass
class Gogo2PhaseRunnerCfg(Gogo2SupervisedRunnerCfg):
    experiment_name = "gogo2_dreamwaq_phase"

    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = {"policy": ["policy", "gait_command"], "critic": ["critic"]}
        self.policy.actor_conditioning_group = "gait_command"
