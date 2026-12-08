from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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
    def test_real_reward_and_curriculum_managers_expand_before_reward_reset(self) -> None:
        from isaaclab.managers import CurriculumManager, CurriculumTermCfg, RewardManager, RewardTermCfg
        from isaaclab_ext.a1_locomotion.velocity_command_curriculum import VelocityTrackingCommandCurriculum
        from tests.test_velocity_command_curriculum import make_env

        env = make_env()
        env.num_envs = 4
        env.sim = SimpleNamespace(is_playing=lambda: True)
        env.reward_manager = RewardManager({
            "track_lin_vel_xy_exp": RewardTermCfg(func=lambda env: torch.full((4,), 0.9), weight=1.0),
            "track_ang_vel_z_exp": RewardTermCfg(func=lambda env: torch.full((4,), 0.9), weight=0.5),
        }, env)
        env.curriculum_manager = CurriculumManager(SimpleNamespace(
            command_velocity=CurriculumTermCfg(func=VelocityTrackingCommandCurriculum)), env)
        ids = torch.arange(4)
        env.curriculum_manager.compute(ids)
        for _ in range(env.max_episode_length):
            env.reward_manager.compute(env.step_dt)
        env.common_step_counter = env.max_episode_length
        env.episode_length_buf[:] = env.max_episode_length
        env.curriculum_manager.compute(ids)
        logged = env.curriculum_manager.reset(ids)
        self.assertAlmostEqual(logged["Curriculum/command_velocity/x_max"], 1.0)
        self.assertAlmostEqual(logged["Curriculum/command_velocity/yaw_max"], 1.3)
        self.assertAlmostEqual(logged["Curriculum/command_velocity/linear_tracking"], 0.9, places=4)
        self.assertIsInstance(env.curriculum_manager.cfg.command_velocity.func, VelocityTrackingCommandCurriculum)
        env.reward_manager.reset(ids)
        env.episode_length_buf[:] = 0
        env.curriculum_manager.compute(ids)
        self.assertEqual(env.curriculum_manager.cfg.command_velocity.func.state_dict()["episode_count"], 0)

    def test_calibrated_flat_and_terrain_use_finite_reference_l1_height(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg,
            GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg,
        )
        for profile in ("flat_go2_calibrated", "flat_go2_calibrated_no_clearance", " FLAT_GO2_CALIBRATED "):
            for env_type in (GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg,
                             GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg):
                with self.subTest(profile=profile, env=env_type.__name__), patch.dict(
                    os.environ, {"GOGO_REWARD_PROFILE": profile}
                ):
                    cfg = env_type()
                    self.assertEqual(cfg.rewards.base_height_l2.weight, -5.0)
                    self.assertIs(cfg.rewards.base_height_l2.func, gogo_mdp.finite_base_height_l1)
                    self.assertEqual(cfg.rewards.base_height_l2.params["target_height"], 0.314)
                    self.assertEqual(cfg.rewards.base_height_l2.params["sensor_cfg"].name,
                                     cfg.observations.amp_state.base_height.params["sensor_cfg"].name)

    def test_terrain_command_curriculum_is_wired_and_play_disables_it(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg,
        )
        from isaaclab_ext.a1_locomotion.terrain_recovery_env_cfg import (
            GogoA1PaceDreamWaQAMPTerrainRecoveryPlayEnvCfg,
        )
        cfg = GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg()
        self.assertIsNotNone(getattr(cfg.curriculum, "command_velocity", None))
        self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_x, (-0.6, 0.8))
        self.assertEqual(cfg.commands.base_velocity.ranges.ang_vel_z, (-1.1, 1.1))
        play = GogoA1PaceDreamWaQAMPTerrainRecoveryPlayEnvCfg()
        self.assertIsNone(play.curriculum.command_velocity)

    def test_amp_terrain_curriculum_uses_80_percent_flat_and_scaled_rough_mix(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg,
        )

        terrains = GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg().scene.terrain.terrain_generator.sub_terrains
        self.assertEqual(GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg().scene.terrain.terrain_generator.num_cols, 100)
        expected = {
            "flat": 0.80,
            "pyramid_stairs": 0.07,
            "pyramid_stairs_inv": 0.07,
            "boxes": 0.02,
            "random_rough": 0.02,
            "hf_pyramid_slope": 0.01,
            "hf_pyramid_slope_inv": 0.01,
        }
        self.assertEqual(set(terrains), set(expected))
        for name, proportion in expected.items():
            with self.subTest(terrain=name):
                self.assertAlmostEqual(terrains[name].proportion, proportion)
        self.assertAlmostEqual(sum(terrain.proportion for terrain in terrains.values()), 1.0)
        self.assertEqual(
            GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg().curriculum.terrain_type_metrics.func.__name__,
            "terrain_type_metrics",
        )

    def test_fixed_command_diagnostic_disables_expansion(self) -> None:
        from training.isaaclab_train import _gogo_apply_terrain_and_command_overrides
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg,
        )
        cfg = GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg()
        with patch.dict(os.environ, {"GOGO_FIXED_COMMAND": "0.4,0,0"}):
            _gogo_apply_terrain_and_command_overrides(cfg)
        self.assertIsNone(getattr(cfg.curriculum, "command_velocity", None))
        self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_x, (0.4, 0.4))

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

    def test_terrain_continuation_has_no_unvalidated_hip_symmetry_reward(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg,
        )

        env_cfg = GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg()

        self.assertIsNone(env_cfg.rewards.pace_hip_abduction_symmetry)
        for name in ("pace_leg_joint_symmetry", "pace_action_symmetry", "pace_action_rate_symmetry"):
            self.assertFalse(hasattr(env_cfg.rewards, name) and getattr(env_cfg.rewards, name) is not None)

    def test_terrain_go2_tracking_matches_reference_reward_numerically(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
            GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg,
        )

        with patch.dict(os.environ, {"GOGO_REWARD_PROFILE": "terrain_go2_tracking_no_hip"}):
            cfg = GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg()
        command = torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.3, 0.4]])
        linear = torch.tensor([[0.4, 0.0, 0.0], [0.6, 0.2, 0.0], [0.0, 0.1, 0.0]])
        angular = torch.tensor([[0.0, 0.0, 0.2], [0.0, 0.0, -0.3], [0.0, 0.0, 0.1]])
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda name: command),
            scene={"robot": SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=linear, root_ang_vel_b=angular))},
        )
        lin_term, yaw_term = cfg.rewards.track_lin_vel_xy_exp, cfg.rewards.track_ang_vel_z_exp
        expected_lin = torch.exp(-torch.square(command[:, :2] - linear[:, :2]).sum(dim=1) / 0.25)
        expected_yaw = 0.5 * torch.exp(-torch.square(command[:, 2] - angular[:, 2]) / 0.25)
        torch.testing.assert_close(lin_term.weight * lin_term.func(env, **lin_term.params), expected_lin)
        torch.testing.assert_close(yaw_term.weight * yaw_term.func(env, **yaw_term.params), expected_yaw)
        self.assertIsNone(cfg.rewards.pace_hip_abduction_symmetry)
        self.assertFalse(cfg.amp_expert_state_initialization)
        self.assertEqual(cfg.rewards.paper_non_foot_collision.params["sensor_cfg"].body_names, (".*_thigh",))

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
