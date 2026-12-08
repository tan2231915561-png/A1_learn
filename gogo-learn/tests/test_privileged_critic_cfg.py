import os
from pathlib import Path

os.environ.setdefault("A1_PACE_REPOSITORY_ROOT", str(Path(
    r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\pace-sim2real")))
os.environ.setdefault("A1_PACE_FIT_MANIFEST", str(Path(os.environ["A1_PACE_REPOSITORY_ROOT"]) /
    "logs/pace/a1/26_08_13_14-55-03/a1_pace_fit_manifest.posthoc.json"))

from tests.pace_test_app import simulation_app  # noqa: E402,F401


def test_privileged_tasks_keep_actor_and_reset_contract():
    from isaaclab_ext.a1_locomotion.privileged_critic_env_cfg import (
        PrivilegedTerrainEnvCfg, PrivilegedRunnerCfg, SampledPrivilegedRunnerCfg,
        TrackedMaterialRandomization,
    )
    from isaaclab_ext.a1_locomotion.go2_zero_offset_trial_env_cfg import GogoA1DreamWaQAMPGo2ZeroOffsetEnvCfg
    from gogo_learn.dreamwaq.privileged_checkpoint import PRIVILEGED_CRITIC_CONTRACT
    original, cfg = GogoA1DreamWaQAMPGo2ZeroOffsetEnvCfg(), PrivilegedTerrainEnvCfg()
    assert cfg.observations.policy.to_dict() == original.observations.policy.to_dict()
    assert not cfg.observations.critic.enable_corruption
    assert cfg.privileged_critic_contract == PRIVILEGED_CRITIC_CONTRACT
    assert not cfg.amp_expert_state_initialization
    assert cfg.events.physics_material.func is TrackedMaterialRandomization
    for name in ("friction_coefficient", "restitution_coefficient", "p_gain_multiplier", "d_gain_multiplier"):
        term = getattr(cfg.observations.critic, name)
        assert term.noise is None
    plain, sampled = PrivilegedRunnerCfg(), SampledPrivilegedRunnerCfg()
    assert plain.policy.actor_cenet_mode == "deterministic"
    assert not plain.policy.cenet_sample_velocity
    assert sampled.policy.actor_cenet_mode == "sample"
    assert sampled.policy.cenet_sample_velocity
    assert sampled.policy.critic_velocity_slice == (45, 48)
    assert sampled.algorithm.amp_task_reward_lerp == 0.9
    assert sampled.algorithm.amp_reward_coef == 0.5


def test_privileged_tasks_retain_validated_terrain_fixes():
    from isaaclab_ext.a1_locomotion.privileged_critic_env_cfg import PrivilegedTerrainEnvCfg, PrivilegedFlatPlayEnvCfg
    from isaaclab_ext.a1_locomotion.terrain_traversal_command import TerrainTraversalCommand, terrain_traversal_curriculum
    from isaaclab_ext.a1_locomotion.curriculum_rough_terrain import HfCurriculumRoughTerrainCfg
    from isaaclab_ext.a1_locomotion.pace_torque_reporting import ReportedPaceDCMotor
    from isaaclab_ext.a1_locomotion import mdp

    cfg = PrivilegedTerrainEnvCfg()
    assert cfg.scene.robot.spawn.articulation_props.enabled_self_collisions
    assert cfg.rewards.dreamwaq_foot_clearance.weight == -0.5
    assert cfg.rewards.base_height_l2.weight == -5.0
    assert cfg.rewards.base_height_l2.func is mdp.finite_base_height_l1
    assert cfg.commands.base_velocity.class_type is TerrainTraversalCommand
    assert cfg.commands.base_velocity.resampling_time_range == (5.0, 10.0)
    assert cfg.curriculum.terrain_levels.func is terrain_traversal_curriculum
    assert cfg.curriculum.command_velocity is not None
    assert isinstance(cfg.scene.terrain.terrain_generator.sub_terrains["random_rough"], HfCurriculumRoughTerrainCfg)
    assert cfg.scene.terrain.terrain_generator.sub_terrains["flat"].proportion == 0.80
    assert cfg.scene.robot.actuators["base_legs"].class_type is ReportedPaceDCMotor
    assert cfg.scene.robot.actuators["base_legs"].encoder_bias == 0.0
    assert cfg.events.motor_zero_offset.params["offset_range"] == (-0.035, 0.035)
    assert cfg.rewards.paper_non_foot_collision.func is mdp.non_foot_contact_count
    assert cfg.scene.contact_forces.history_length >= cfg.decimation
    assert not cfg.amp_expert_state_initialization

    play = PrivilegedFlatPlayEnvCfg()
    assert play.scene.robot.spawn.articulation_props.enabled_self_collisions
    assert play.scene.robot.actuators["base_legs"].encoder_bias == 0.0
    assert play.events.motor_zero_offset is None
    assert play.scene.terrain.terrain_type == "plane"
    assert play.scene.terrain.terrain_generator is None


def test_training_legacy_migration_keeps_corrected_history(tmp_path):
    import torch
    from training.isaaclab_train import _gogo_restore_migrated_checkpoint_contract
    from isaaclab_ext.a1_locomotion.privileged_critic_env_cfg import PrivilegedTerrainEnvCfg, SampledPrivilegedRunnerCfg
    from gogo_learn.dreamwaq.privileged_checkpoint import PRIVILEGED_CRITIC_CONTRACT

    saved = {"privileged_critic_contract": PRIVILEGED_CRITIC_CONTRACT,
             "dreamwaq_observation_contract": {"history_length": 5, "history_includes_current": False,
                  "current_obs_dim": 45, "reconstruction_target_group": None,
                  "cenet_sample_velocity": True, "actor_cenet_mode": "sample"}}
    path = tmp_path / "model_20097.pt"
    torch.save(saved, path)
    cfg, agent = PrivilegedTerrainEnvCfg(), SampledPrivilegedRunnerCfg()
    _gogo_restore_migrated_checkpoint_contract(cfg, agent, path)
    assert cfg.observations.policy.history_length == 6
    assert agent.policy.history_length == 5
    assert agent.policy.history_includes_current
    assert agent.policy.reconstruction_target_group == "cenet_target"
    assert agent.policy.cenet_sample_velocity
    assert agent.policy.actor_cenet_mode == "sample"


def test_inference_metadata_installs_material_cache_refresh():
    from gogo_learn.dreamwaq.checkpoint import apply_checkpoint_history
    from gogo_learn.dreamwaq.privileged_checkpoint import PRIVILEGED_CRITIC_CONTRACT
    from isaaclab_ext.a1_locomotion.privileged_critic_env_cfg import TrackedMaterialRandomization, PrivilegedRunnerCfg
    from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import GogoA1PaceDreamWaQAMPContinuationFlatPlayEnvCfg
    cfg, agent = GogoA1PaceDreamWaQAMPContinuationFlatPlayEnvCfg(), PrivilegedRunnerCfg()
    saved = {"privileged_critic_contract": PRIVILEGED_CRITIC_CONTRACT,
             "dreamwaq_observation_contract": {"history_length": 5, "history_includes_current": True,
                  "current_obs_dim": 45, "reconstruction_target_group": "cenet_target"}}
    apply_checkpoint_history(saved, "model.pt", cfg, agent.policy)
    assert cfg.events.physics_material.func is TrackedMaterialRandomization
    assert cfg.privileged_critic_contract == PRIVILEGED_CRITIC_CONTRACT
