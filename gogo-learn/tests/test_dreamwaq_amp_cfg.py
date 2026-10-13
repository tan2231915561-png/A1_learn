from __future__ import annotations

import os
from pathlib import Path
import unittest

import gymnasium as gym
import torch

SNAPSHOT_ROOT = Path(r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot")
PACE_ROOT = SNAPSHOT_ROOT / "pace-sim2real"
PACE_MANIFEST = PACE_ROOT / "logs/pace/a1/26_08_13_14-55-03/a1_pace_fit_manifest.posthoc.json"
os.environ["A1_PACE_REPOSITORY_ROOT"] = str(PACE_ROOT)
os.environ["A1_PACE_FIT_MANIFEST"] = str(PACE_MANIFEST)

from tests.pace_test_app import simulation_app  # noqa: E402,F401

from isaaclab.managers import ObservationTermCfg  # noqa: E402
from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (  # noqa: E402
    GogoA1PaceDreamWaQAMPEnvCfg,
    GogoA1PaceDreamWaQAMPPlayEnvCfg,
    GogoA1PaceDreamWaQAMPReferenceParityEnvCfg,
)
from isaaclab_ext.a1_locomotion.pace_dreamwaq_reference_env_cfg import (  # noqa: E402
    GogoA1PaceDreamWaQReferenceEnvCfg,
)
from isaaclab_ext.a1_locomotion import mdp as gogo_mdp  # noqa: E402
from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import GogoA1PaceDreamWaQAMPRunnerCfg  # noqa: E402


TRAIN_TASK = "Gogo-A1-PACE-DreamWaQ-AMP-v0"
PLAY_TASK = "Gogo-A1-PACE-DreamWaQ-AMP-Play-v0"
FLAT_PLAY_TASK = "Gogo-A1-PACE-DreamWaQ-AMP-Flat-Play-v0"
FLAT_TRAIN_TASK = "Gogo-A1-PACE-DreamWaQ-AMP-Flat-v0"
PARITY_TRAIN_TASK = "Gogo-A1-PACE-DreamWaQ-AMP-Reference-Parity-v0"
REFERENCE_TRAIN_TASK = "Gogo-A1-PACE-DreamWaQ-AMP-Reference-v0"
REFERENCE_PLAY_TASK = "Gogo-A1-PACE-DreamWaQ-AMP-Reference-Play-v0"


class DreamWaQAMPEnvironmentCfgTest(unittest.TestCase):
    def test_recovery_play_preserves_training_terrain_without_training_noise_and_resets(self) -> None:
        from isaaclab.envs.mdp import UniformVelocityCommand
        from isaaclab_ext.a1_locomotion.curriculum_rough_terrain import HfCurriculumRoughTerrainCfg
        from isaaclab_ext.a1_locomotion.pace_torque_reporting import ReportedPaceDCMotor
        from isaaclab_ext.a1_locomotion.terrain_recovery_env_cfg import (
            GogoA1PaceDreamWaQAMPTerrainRecoveryPlayEnvCfg,
        )

        cfg = GogoA1PaceDreamWaQAMPTerrainRecoveryPlayEnvCfg()
        self.assertIsInstance(cfg.scene.terrain.terrain_generator.sub_terrains["random_rough"],
                              HfCurriculumRoughTerrainCfg)
        self.assertIs(cfg.scene.robot.actuators["base_legs"].class_type, ReportedPaceDCMotor)
        self.assertFalse(cfg.observations.policy.enable_corruption)
        self.assertFalse(cfg.observations.critic.enable_corruption)
        self.assertFalse(cfg.amp_expert_state_initialization)
        self.assertIsNone(cfg.events.push_robot)
        self.assertIsNone(cfg.events.base_external_force_torque)
        self.assertIsNone(cfg.curriculum.terrain_levels)
        self.assertIs(cfg.commands.base_velocity.class_type, UniformVelocityCommand)
        spec = gym.spec("Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Recovery-Play-v0")
        self.assertTrue(spec.kwargs["env_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQAMPTerrainRecoveryPlayEnvCfg"))

    def test_continuation_critic_is_clean_while_training_actor_remains_noisy(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPContinuationEnvCfg,
            GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg,
        )
        from isaaclab_ext.a1_locomotion.terrain_recovery_env_cfg import (
            GogoA1PaceDreamWaQAMPTerrainRecoveryEnvCfg,
        )

        for env_type in (GogoA1PaceDreamWaQAMPContinuationEnvCfg,
                         GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg,
                         GogoA1PaceDreamWaQAMPTerrainRecoveryEnvCfg):
            with self.subTest(env=env_type.__name__):
                cfg = env_type()
                self.assertFalse(cfg.observations.critic.enable_corruption)
                for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "height_scan"):
                    self.assertIsNone(getattr(cfg.observations.critic, name).noise)
                self.assertTrue(cfg.observations.policy.enable_corruption)
                self.assertIsNotNone(cfg.observations.policy.joint_vel.noise)
                self.assertFalse(cfg.observations.cenet_target.enable_corruption)

    def test_continuation_task_and_amp_share_local_height_scan(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPContinuationEnvCfg,
            GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg,
            GogoA1PaceDreamWaQAMPContinuationPlayEnvCfg,
            GogoA1PaceDreamWaQAMPContinuationFlatPlayEnvCfg,
        )
        from isaaclab_ext.a1_locomotion.terrain_recovery_env_cfg import (
            GogoA1PaceDreamWaQAMPTerrainRecoveryEnvCfg,
        )

        for env_type in (GogoA1PaceDreamWaQAMPContinuationEnvCfg,
                         GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg,
                         GogoA1PaceDreamWaQAMPTerrainRecoveryEnvCfg,
                         GogoA1PaceDreamWaQAMPContinuationPlayEnvCfg,
                         GogoA1PaceDreamWaQAMPContinuationFlatPlayEnvCfg):
            with self.subTest(env=env_type.__name__):
                cfg = env_type()
                reward_sensor = cfg.rewards.base_height_l2.params["sensor_cfg"]
                amp_sensor = cfg.observations.amp_state.base_height.params["sensor_cfg"]
                self.assertEqual(reward_sensor.name, "base_height_scanner")
                self.assertEqual(amp_sensor.name, reward_sensor.name)
                self.assertEqual(cfg.rewards.base_height_l2.params["target_height"], 0.314)
                self.assertEqual(cfg.scene.base_height_scanner.pattern_cfg.size, [0.3, 0.3])
                self.assertEqual(cfg.scene.base_height_scanner.pattern_cfg.resolution, 0.05)
                self.assertEqual(cfg.scene.height_scanner.pattern_cfg.size, [1.6, 1.0])

    def test_continuation_cenet_uses_past_only_history_and_clean_current_target(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg,
            GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg,
            GogoA1PaceDreamWaQAMPContinuationFlatPlayEnvCfg,
        )
        from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import (
            GogoA1PaceDreamWaQAMPContinuationRunnerCfg,
            GogoA1PaceDreamWaQAMPContinuationPlayRunnerCfg,
        )

        for env_type in (
            GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg,
            GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg,
            GogoA1PaceDreamWaQAMPContinuationFlatPlayEnvCfg,
        ):
            with self.subTest(env=env_type.__name__):
                cfg = env_type()
                self.assertEqual(cfg.observations.policy.history_length, 6)
                target = cfg.observations.cenet_target
                self.assertEqual(target.history_length, 0)
                self.assertFalse(target.enable_corruption)
                for name in ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions"):
                    actor_term = getattr(cfg.observations.policy, name)
                    clean_term = getattr(target, name)
                    self.assertIs(clean_term.func, actor_term.func)
                    self.assertEqual(clean_term.scale, actor_term.scale)
                    self.assertEqual(clean_term.params, actor_term.params)

        for runner_type in (GogoA1PaceDreamWaQAMPContinuationRunnerCfg, GogoA1PaceDreamWaQAMPContinuationPlayRunnerCfg):
            runner = runner_type()
            self.assertTrue(runner.policy.history_includes_current)
            self.assertEqual(runner.policy.history_length, 5)
            self.assertEqual(runner.policy.reconstruction_target_group, "cenet_target")
            self.assertEqual(runner.algorithm.cenet_reconstruction_target, "current")

    def test_continuation_acceleration_uses_control_step_function(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPContinuationEnvCfg,
            GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg,
        )

        for env_type in (GogoA1PaceDreamWaQAMPContinuationEnvCfg, GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg):
            cfg = env_type()
            self.assertIs(cfg.rewards.dof_acc_l2.func, gogo_mdp.dreamwaq_joint_acc_l2)
            self.assertEqual(cfg.decimation * cfg.sim.dt, 0.02)

    def test_amp_flat_train_is_a_real_plane_with_amp_runner(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg,
        )
        from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import (
            GogoA1PaceDreamWaQAMPContinuationRunnerCfg,
        )

        cfg = GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg()
        spec = gym.spec(FLAT_TRAIN_TASK)
        runner = GogoA1PaceDreamWaQAMPContinuationRunnerCfg()

        self.assertEqual(cfg.scene.terrain.terrain_type, "plane")
        self.assertIsNone(cfg.scene.terrain.terrain_generator)
        self.assertIsNone(cfg.events.base_external_force_torque)
        self.assertIsNotNone(cfg.events.push_robot)
        self.assertEqual(cfg.events.push_robot.mode, "interval")
        self.assertEqual(cfg.events.push_robot.interval_range_s, (6.0, 10.0))
        self.assertIs(cfg.rewards.base_height_l2.func, gogo_mdp.reference_base_height_l1)
        self.assertEqual(cfg.rewards.base_height_l2.params["target_height"], 0.314)
        self.assertTrue(spec.kwargs["env_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg"
        ))
        self.assertTrue(spec.kwargs["rsl_rl_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQAMPContinuationRunnerCfg"
        ))

        from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import (
            GogoA1PaceDreamWaQAMPReferenceParityRunnerCfg,
        )

        runner = GogoA1PaceDreamWaQAMPReferenceParityRunnerCfg()
        self.assertEqual(runner.algorithm.amp_reward_coef, 2.0)
        self.assertEqual(runner.algorithm.amp_task_reward_lerp, 0.1)
        self.assertEqual(runner.algorithm.amp_reward_mode, "lerp")
        self.assertEqual(runner.class_name, "DreamWaQAMPOnPolicyRunner")
        self.assertEqual(runner.algorithm.class_name, "DreamWaQAMPPPO")

    def test_amp_flat_play_is_a_real_plane_with_continuation_contract(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPContinuationFlatPlayEnvCfg,
        )
        from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import (
            GogoA1PaceDreamWaQAMPContinuationPlayRunnerCfg,
        )

        cfg = GogoA1PaceDreamWaQAMPContinuationFlatPlayEnvCfg()
        spec = gym.spec(FLAT_PLAY_TASK)
        runner = GogoA1PaceDreamWaQAMPContinuationPlayRunnerCfg()

        self.assertEqual(cfg.scene.terrain.terrain_type, "plane")
        self.assertIsNone(cfg.scene.terrain.terrain_generator)
        self.assertTrue(spec.kwargs["env_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQAMPContinuationFlatPlayEnvCfg"
        ))
        self.assertTrue(spec.kwargs["rsl_rl_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQAMPContinuationPlayRunnerCfg"
        ))
        self.assertEqual(runner.class_name, "DreamWaQOnPolicyRunner")
        self.assertEqual(runner.algorithm.class_name, "DreamWaQPPO")

    def test_amp_branch_reuses_reference_task_without_manual_style_terms(self) -> None:
        amp = GogoA1PaceDreamWaQAMPEnvCfg()

        self.assertEqual(amp.rewards.track_lin_vel_xy_exp.weight, 1.5)
        self.assertEqual(amp.rewards.track_ang_vel_z_exp.weight, 0.75)
        self.assertEqual(amp.rewards.dof_pos_limits.weight, -2.0)
        self.assertIsNone(amp.rewards.hip_joint_deviation)
        self.assertIsNone(amp.rewards.standing_hip_joint_deviation)
        self.assertEqual(amp.commands.base_velocity.resampling_time_range, (10.0, 10.0))
        self.assertEqual(amp.scene.terrain.max_init_terrain_level, 5)

    def test_amp_reference_diagnostic_tasks_are_registered_separately(self) -> None:
        train = gym.spec(REFERENCE_TRAIN_TASK)
        play = gym.spec(REFERENCE_PLAY_TASK)
        self.assertTrue(train.kwargs["env_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQAMPReferenceEnvCfg"))
        self.assertTrue(play.kwargs["env_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQAMPReferencePlayEnvCfg"))

    def test_default_amp_task_reuses_stable_mixed_terrain_continuation(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPContinuationEnvCfg,
        )
        from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import (
            GogoA1PaceDreamWaQAMPContinuationRunnerCfg,
        )

        env_cfg = GogoA1PaceDreamWaQAMPContinuationEnvCfg()
        runner_cfg = GogoA1PaceDreamWaQAMPContinuationRunnerCfg()

        self.assertEqual(env_cfg.scene.terrain.max_init_terrain_level, 3)
        self.assertTrue(env_cfg.scene.terrain.terrain_generator.curriculum)
        self.assertIsNotNone(env_cfg.curriculum.terrain_levels)
        self.assertIsNotNone(env_cfg.events.push_robot)
        self.assertIsNotNone(env_cfg.events.base_external_force_torque)
        self.assertIsNotNone(env_cfg.events.actuator_gains)
        self.assertEqual(env_cfg.events.push_robot.interval_range_s, (6.0, 10.0))
        self.assertEqual(env_cfg.events.physics_material.params["static_friction_range"], (0.55, 1.25))
        self.assertEqual(env_cfg.events.add_base_mass.params["mass_distribution_params"], (-0.75, 1.5))
        self.assertTrue(runner_cfg.policy.actor_obs_normalization)
        self.assertTrue(runner_cfg.policy.history_includes_current)
        self.assertEqual(runner_cfg.policy.cenet_decoder_hidden_dims, [64, 128])
        self.assertEqual(runner_cfg.policy.critic_velocity_slice, (45, 48))
        self.assertEqual(runner_cfg.algorithm.class_name, "DreamWaQAMPPPO")
        self.assertEqual(runner_cfg.algorithm.amp_reward_coef, 2.0)
        self.assertEqual(runner_cfg.algorithm.amp_task_reward_lerp, 0.1)

    def test_amp_reward_time_step_matches_policy_control_period(self) -> None:
        from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import (
            GogoA1PaceDreamWaQAMPContinuationRunnerCfg,
        )

        runner_cfg = GogoA1PaceDreamWaQAMPContinuationRunnerCfg()

        self.assertEqual(runner_cfg.algorithm.amp_time_step, 0.02)

    def test_amp_branch_keeps_reference_mixed_terrain_distribution(self) -> None:
        cfg = GogoA1PaceDreamWaQAMPEnvCfg()
        terrains = cfg.scene.terrain.terrain_generator.sub_terrains

        self.assertEqual(terrains["flat"].proportion, 0.20)
        self.assertAlmostEqual(sum(term.proportion for term in terrains.values()), 1.0)
        self.assertAlmostEqual(terrains["pyramid_stairs"].proportion, 0.10)
        self.assertAlmostEqual(terrains["pyramid_stairs_inv"].proportion, 0.10)
        self.assertAlmostEqual(terrains["boxes"].proportion, 0.25)
        self.assertAlmostEqual(terrains["random_rough"].proportion, 0.25)
        self.assertAlmostEqual(terrains["hf_pyramid_slope"].proportion, 0.05)
        self.assertAlmostEqual(terrains["hf_pyramid_slope_inv"].proportion, 0.05)

    def test_play_branch_uses_same_motion_contract_without_training_randomization(self) -> None:
        cfg = GogoA1PaceDreamWaQAMPPlayEnvCfg()

        self.assertEqual(cfg.rewards.track_lin_vel_xy_exp.weight, 1.5)
        self.assertIsNone(cfg.rewards.hip_joint_deviation)
        self.assertIsNone(cfg.rewards.standing_hip_joint_deviation)
        self.assertFalse(cfg.observations.policy.enable_corruption)
        self.assertFalse(cfg.observations.critic.enable_corruption)

    def test_amp_tasks_are_registered_without_replacing_the_base_task(self) -> None:
        train = gym.spec(TRAIN_TASK)
        play = gym.spec(PLAY_TASK)
        base = gym.spec("Gogo-A1-PACE-DreamWaQ-PaperRewards-MixedTerrain-v0")

        self.assertTrue(train.kwargs["env_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQAMPContinuationEnvCfg"))
        self.assertTrue(play.kwargs["env_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQAMPContinuationPlayEnvCfg"))
        self.assertTrue(train.kwargs["rsl_rl_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQAMPContinuationRunnerCfg"))
        self.assertTrue(play.kwargs["rsl_rl_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQAMPContinuationPlayRunnerCfg"))
        self.assertIn("MixedTerrainEnvCfg", base.kwargs["env_cfg_entry_point"])

    def test_amp_play_runner_has_no_training_side_manifest_dependency(self) -> None:
        from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import GogoA1PaceDreamWaQAMPPlayRunnerCfg

        cfg = GogoA1PaceDreamWaQAMPPlayRunnerCfg()

        self.assertEqual(cfg.class_name, "DreamWaQOnPolicyRunner")
        self.assertEqual(cfg.algorithm.class_name, "DreamWaQPPO")
        self.assertFalse(hasattr(cfg.algorithm, "amp_manifest_path"))

    def test_strict_reference_amp_branch_keeps_max_init_level_five(self) -> None:
        cfg = GogoA1PaceDreamWaQAMPEnvCfg()
        self.assertEqual(cfg.scene.terrain.max_init_terrain_level, 5)

    def test_amp_runner_uses_custom_runner_algorithm_and_reviewed_manifest(self) -> None:
        cfg = GogoA1PaceDreamWaQAMPRunnerCfg()

        self.assertEqual(cfg.class_name, "DreamWaQAMPOnPolicyRunner")
        self.assertEqual(cfg.algorithm.class_name, "DreamWaQAMPPPO")
        self.assertEqual(cfg.algorithm.amp_reward_coef, 0.5)
        self.assertEqual(cfg.algorithm.amp_discriminator_hidden_dims, [1024, 512])
        self.assertIsNone(cfg.algorithm.amp_discriminator_lr)
        self.assertEqual(cfg.algorithm.amp_replay_buffer_size, 1_000_000)
        self.assertFalse(cfg.algorithm.adaboot)
        self.assertTrue(Path(cfg.algorithm.amp_manifest_path).is_file())
        self.assertTrue(cfg.algorithm.amp_manifest_path.endswith(
            "a1_pace_mpc_actual_complete_ramps_20261008_015343\\manifest.json"
        ))
        self.assertEqual(cfg.policy.history_length, 5)
        self.assertTrue(cfg.policy.history_includes_current)
        self.assertEqual(cfg.policy.velocity_target_group, "velocity_target")
        self.assertIsNone(cfg.policy.critic_velocity_slice)
        self.assertFalse(cfg.policy.actor_obs_normalization)
        self.assertFalse(cfg.policy.critic_obs_normalization)
        self.assertFalse(cfg.policy.velocity_target_normalization)
        self.assertEqual(cfg.policy.cenet_decoder_hidden_dims, [128, 128])

    def test_reference_style_action_clipping_is_enabled_for_amp_runners(self) -> None:
        from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import (
            GogoA1PaceAMPMLPFlatRunnerCfg,
            GogoA1PaceDreamWaQAMPContinuationRunnerCfg,
        )

        self.assertEqual(GogoA1PaceDreamWaQAMPContinuationRunnerCfg().clip_actions, 100.0)
        self.assertEqual(GogoA1PaceAMPMLPFlatRunnerCfg().clip_actions, 100.0)

    def test_reference_parity_flat_task_uses_reference_commands_with_expert_reset_mix(self) -> None:
        cfg = GogoA1PaceDreamWaQAMPReferenceParityEnvCfg()
        spec = gym.spec(PARITY_TRAIN_TASK)

        self.assertEqual(cfg.scene.terrain.terrain_type, "plane")
        self.assertTrue(cfg.amp_expert_state_initialization)
        self.assertEqual(cfg.amp_expert_state_initialization_prob, 0.85)
        self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_x, (-1.0, 1.0))
        self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_y, (-1.0, 1.0))
        self.assertEqual(cfg.commands.base_velocity.ranges.ang_vel_z, (-1.0, 1.0))
        self.assertEqual(cfg.commands.base_velocity.resampling_time_range, (10.0, 10.0))
        self.assertTrue(spec.kwargs["rsl_rl_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQAMPReferenceParityRunnerCfg"
        ))

    def test_amp_observation_groups_have_the_speed_agnostic_contract(self) -> None:
        cfg = GogoA1PaceDreamWaQAMPEnvCfg()

        term_names = [
            name for name, value in vars(cfg.observations.amp_state).items()
            if isinstance(value, ObservationTermCfg)
        ]
        self.assertEqual(term_names, ["joint_pos", "base_lin_vel", "base_ang_vel", "joint_vel", "base_height"])
        self.assertFalse(cfg.observations.amp_state.enable_corruption)

    def test_amp_training_changes_only_the_algorithm_and_amp_observation_group(self) -> None:
        reference = GogoA1PaceDreamWaQReferenceEnvCfg()
        amp = GogoA1PaceDreamWaQAMPEnvCfg()

        for name in vars(reference.rewards):
            reference_term = getattr(reference.rewards, name)
            amp_term = getattr(amp.rewards, name)
            if reference_term is None:
                self.assertIsNone(amp_term)
            else:
                self.assertEqual(reference_term.weight, amp_term.weight, msg=name)
        self.assertEqual(amp.commands.base_velocity.ranges.lin_vel_x, reference.commands.base_velocity.ranges.lin_vel_x)
        self.assertEqual(amp.commands.base_velocity.ranges.lin_vel_y, reference.commands.base_velocity.ranges.lin_vel_y)
        self.assertEqual(amp.commands.base_velocity.ranges.ang_vel_z, reference.commands.base_velocity.ranges.ang_vel_z)
        self.assertEqual(amp.scene.terrain.terrain_generator.num_rows, reference.scene.terrain.terrain_generator.num_rows)
        self.assertEqual(amp.scene.terrain.terrain_generator.num_cols, reference.scene.terrain.terrain_generator.num_cols)


if __name__ == "__main__":
    unittest.main()
