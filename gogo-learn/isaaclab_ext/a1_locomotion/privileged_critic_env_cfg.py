"""Opt-in A1 continuation tasks with the additional Go2 privileged inputs."""

from copy import deepcopy

import isaaclab.envs.mdp as mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from gogo_learn.dreamwaq import privileged_observations as privileged
from gogo_learn.dreamwaq.privileged_checkpoint import PRIVILEGED_CRITIC_CONTRACT
from .agents.rsl_rl_ppo_cfg import GogoA1PaceDreamWaQAMPContinuationRunnerCfg
from .go2_zero_offset_trial_env_cfg import (
    GogoA1DreamWaQAMPGo2ZeroOffsetEnvCfg,
    GogoA1DreamWaQAMPGo2ZeroOffsetPlayEnvCfg,
)
from .pace_dreamwaq_amp_env_cfg import (
    A1DreamWaQAMPContinuationObservationsCfg,
)


class TrackedMaterialRandomization(mdp.randomize_rigid_body_material):
    """Keep the existing sampler and refresh the GPU critic summary afterwards."""

    def __call__(self, env, env_ids, static_friction_range, dynamic_friction_range,
                 restitution_range, num_buckets, asset_cfg, make_consistent=False):
        super().__call__(env, env_ids, static_friction_range, dynamic_friction_range,
                         restitution_range, num_buckets, asset_cfg, make_consistent)
        privileged.cache_material_properties(self.asset)


@configclass
class PrivilegedCriticCfg(A1DreamWaQAMPContinuationObservationsCfg.CriticCfg):
    # Keep the 235D prefix intact, including velocity at indices [45:48].
    friction_coefficient = ObsTerm(func=privileged.material_friction)
    restitution_coefficient = ObsTerm(func=privileged.material_restitution)
    p_gain_multiplier = ObsTerm(func=privileged.joint_gain_multipliers, params={"gain": "stiffness"})
    d_gain_multiplier = ObsTerm(func=privileged.joint_gain_multipliers, params={"gain": "damping"})


def enable_privileged_critic(cfg):
    """Configure observations and cache invalidation for train or legacy play."""
    cfg.observations.critic = PrivilegedCriticCfg()
    cfg.privileged_critic_contract = deepcopy(PRIVILEGED_CRITIC_CONTRACT)
    material_event = getattr(cfg.events, "physics_material", None)
    if material_event is not None:
        material_event.func = TrackedMaterialRandomization


@configclass
class PrivilegedTerrainEnvCfg(GogoA1DreamWaQAMPGo2ZeroOffsetEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        enable_privileged_critic(self)


@configclass
class PrivilegedFlatPlayEnvCfg(GogoA1DreamWaQAMPGo2ZeroOffsetPlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        enable_privileged_critic(self)


@configclass
class PrivilegedRunnerCfg(GogoA1PaceDreamWaQAMPContinuationRunnerCfg):
    experiment_name = "gogo_a1_amp_privileged_critic_v0"

    def __post_init__(self):
        super().__post_init__()
        self.policy.actor_cenet_mode = "deterministic"
        self.policy.cenet_sample_velocity = False
        self.algorithm.amp_task_reward_lerp = 0.9
        self.algorithm.amp_reward_coef = 0.5


@configclass
class SampledPrivilegedRunnerCfg(PrivilegedRunnerCfg):
    experiment_name = "gogo_a1_amp_privileged_sampled_v0"

    def __post_init__(self):
        super().__post_init__()
        self.policy.actor_cenet_mode = "sample"
        self.policy.cenet_sample_velocity = True
