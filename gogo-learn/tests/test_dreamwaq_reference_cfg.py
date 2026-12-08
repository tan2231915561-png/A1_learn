from __future__ import annotations

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

import gymnasium as gym

from tests.pace_test_app import simulation_app  # noqa: F401
from isaaclab.managers import SceneEntityCfg
from isaaclab_ext.a1_locomotion import mdp as gogo_mdp


class DreamWaQReferenceCfgTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("A1_PACE_REPOSITORY_ROOT", os.environ.get("A1_PACE_REPOSITORY_ROOT", ""))
        import isaaclab_ext.a1_locomotion  # noqa: F401

    def test_reference_task_is_pure_dreamwaq_without_amp_or_manual_hip_terms(self) -> None:
        spec = gym.spec("Gogo-A1-PACE-DreamWaQ-Reference-v0")
        self.assertNotIn("amp", spec.kwargs["env_cfg_entry_point"].lower())
        self.assertIn("pace_dreamwaq_reference_env_cfg", spec.kwargs["env_cfg_entry_point"])
        self.assertIn("GogoA1PaceDreamWaQReferencePPORunnerCfg", spec.kwargs["rsl_rl_cfg_entry_point"])

        from isaaclab_ext.a1_locomotion.pace_dreamwaq_reference_env_cfg import (
            GogoA1PaceDreamWaQReferenceEnvCfg,
        )

        cfg = GogoA1PaceDreamWaQReferenceEnvCfg()
        command = cfg.commands.base_velocity
        self.assertEqual(command.class_type.__name__, "UniformVelocityCommand")
        self.assertTrue(command.heading_command)
        self.assertEqual(command.resampling_time_range, (10.0, 10.0))
        self.assertEqual(command.ranges.lin_vel_x, (-1.0, 1.0))
        self.assertEqual(command.ranges.lin_vel_y, (-1.0, 1.0))
        self.assertEqual(command.ranges.ang_vel_z, (-1.0, 1.0))
        self.assertTrue(cfg.scene.terrain.terrain_generator.curriculum)
        self.assertEqual(cfg.scene.terrain.max_init_terrain_level, 1)
        self.assertEqual(cfg.scene.terrain.terrain_generator.num_rows, 10)
        self.assertEqual(cfg.scene.terrain.terrain_generator.num_cols, 20)
        terrains = cfg.scene.terrain.terrain_generator.sub_terrains
        self.assertIn("flat", terrains)
        self.assertEqual(type(terrains["flat"]).__name__, "MeshPlaneTerrainCfg")
        self.assertAlmostEqual(terrains["flat"].proportion, 0.20)
        self.assertAlmostEqual(sum(terrain.proportion for terrain in terrains.values()), 1.0)
        self.assertEqual(cfg.curriculum.terrain_levels.func.__name__, "terrain_levels_vel_public_init_guard")
        self.assertIsNone(cfg.rewards.hip_joint_deviation)
        self.assertIsNone(cfg.rewards.standing_hip_joint_deviation)
        self.assertEqual(cfg.rewards.track_lin_vel_xy_exp.weight, 1.5)
        self.assertEqual(cfg.rewards.track_ang_vel_z_exp.weight, 0.75)
        self.assertEqual(cfg.rewards.base_height_l2.weight, -5.0)
        self.assertEqual(cfg.rewards.dof_torques_l2.weight, -1.0e-4)
        self.assertEqual(cfg.rewards.dof_pos_limits.weight, -2.0)
        self.assertEqual(cfg.rewards.base_height_l2.params["sensor_cfg"].name, "base_height_scanner")
        self.assertEqual(cfg.rewards.dof_acc_l2.func.__name__, "dreamwaq_joint_acc_l2")
        self.assertIsNone(cfg.rewards.joint_power)
        self.assertIsNone(cfg.rewards.power_distribution)
        self.assertEqual(cfg.rewards.stumble.weight, -0.5)
        self.assertEqual(cfg.rewards.dreamwaq_foot_clearance.params["desired_clearance"], -0.20)
        self.assertEqual(cfg.observations.policy.history_length, 6)
        self.assertEqual(cfg.observations.policy.velocity_commands.scale, (2.0, 2.0, 0.25))
        self.assertEqual(cfg.observations.policy.base_ang_vel.scale, 0.25)
        self.assertEqual(cfg.observations.policy.joint_vel.scale, 0.05)
        self.assertEqual(cfg.observations.policy.joint_pos.noise.n_min, -0.02)
        self.assertEqual(cfg.observations.policy.joint_pos.noise.n_max, 0.02)
        self.assertEqual(cfg.observations.critic.history_length, 3)
        self.assertFalse(cfg.observations.critic.enable_corruption)
        self.assertTrue(hasattr(cfg.observations, "velocity_target"))
        self.assertIsNone(cfg.observations.velocity_target.base_lin_vel.scale)

    def test_reference_base_height_uses_squared_error_at_0314_meters(self) -> None:
        root_pos_w = torch.tensor(
            [[0.0, 0.0, 0.314], [0.0, 0.0, 0.334], [0.0, 0.0, 0.294]],
            dtype=torch.float32,
        )
        ray_hits_w = torch.zeros((3, 1, 3), dtype=torch.float32)
        env = SimpleNamespace(
            scene={
                "robot": SimpleNamespace(data=SimpleNamespace(root_pos_w=root_pos_w)),
                "height_scanner": SimpleNamespace(data=SimpleNamespace(ray_hits_w=ray_hits_w)),
            }
        )

        penalty = gogo_mdp.reference_base_height_l1(
            env,
            target_height=0.314,
            asset_cfg=SceneEntityCfg("robot"),
            sensor_cfg=SceneEntityCfg("height_scanner"),
        )

        expected = torch.tensor([0.0, 0.0004, 0.0004], dtype=torch.float32)
        self.assertTrue(torch.allclose(penalty, expected, atol=1.0e-7))

    def test_reference_runner_starts_with_deterministic_cenet_and_adaboot_velocity_guidance(self) -> None:
        from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import GogoA1PaceDreamWaQReferencePPORunnerCfg

        runner = GogoA1PaceDreamWaQReferencePPORunnerCfg()
        self.assertEqual(runner.policy.init_noise_std, 0.6)
        self.assertEqual(runner.policy.actor_cenet_mode, "deterministic")
        self.assertFalse(runner.policy.cenet_sample_velocity)
        self.assertTrue(runner.policy.detach_cenet_for_actor)
        self.assertTrue(runner.policy.history_includes_current)
        self.assertEqual(runner.policy.velocity_target_group, "velocity_target")
        self.assertIsNone(runner.policy.critic_velocity_slice)
        self.assertEqual(runner.policy.cenet_decoder_hidden_dims, [128, 128])
        self.assertTrue(runner.algorithm.adaboot)
        self.assertEqual(runner.algorithm.cenet_reconstruction_target, "current")
        self.assertEqual(runner.policy.actor_obs_normalization, False)
        self.assertEqual(runner.policy.critic_obs_normalization, False)

    def test_task_weighted_reference_ab_raises_task_and_posture_weights_only(self) -> None:
        spec = gym.spec("Gogo-A1-PACE-DreamWaQ-Reference-TaskWeighted-v0")
        self.assertIn("pace_dreamwaq_reference_env_cfg", spec.kwargs["env_cfg_entry_point"])
        self.assertIn("TaskWeighted", spec.kwargs["rsl_rl_cfg_entry_point"])

        from isaaclab_ext.a1_locomotion.pace_dreamwaq_reference_env_cfg import (
            GogoA1PaceDreamWaQReferenceTaskWeightedEnvCfg,
        )

        cfg = GogoA1PaceDreamWaQReferenceTaskWeightedEnvCfg()
        self.assertEqual(cfg.rewards.track_lin_vel_xy_exp.weight, 2.0)
        self.assertEqual(cfg.rewards.track_ang_vel_z_exp.weight, 1.0)
        self.assertEqual(cfg.rewards.flat_orientation_l2.weight, -0.35)
        self.assertEqual(cfg.rewards.action_smoothness.weight, -0.01)
        self.assertEqual(cfg.rewards.dof_torques_l2.weight, -1.0e-4)

    def test_reference_init0_changes_only_initial_terrain_level(self) -> None:
        spec = gym.spec("Gogo-A1-PACE-DreamWaQ-Reference-Init0-v0")
        self.assertIn("ReferenceInit0", spec.kwargs["rsl_rl_cfg_entry_point"])

        from isaaclab_ext.a1_locomotion.pace_dreamwaq_reference_env_cfg import (
            GogoA1PaceDreamWaQReferenceEnvCfg,
            GogoA1PaceDreamWaQReferenceInit0EnvCfg,
        )

        cfg = GogoA1PaceDreamWaQReferenceInit0EnvCfg()
        reference = GogoA1PaceDreamWaQReferenceEnvCfg()
        self.assertEqual(cfg.scene.terrain.max_init_terrain_level, 0)
        self.assertTrue(cfg.scene.terrain.terrain_generator.curriculum)
        self.assertEqual(cfg.rewards.track_lin_vel_xy_exp.weight, reference.rewards.track_lin_vel_xy_exp.weight)
        self.assertEqual(cfg.rewards.dreamwaq_foot_clearance.weight, reference.rewards.dreamwaq_foot_clearance.weight)

    def test_reference_velocity_weighted_changes_only_velocity_tracking(self) -> None:
        spec = gym.spec("Gogo-A1-PACE-DreamWaQ-Reference-VelocityWeighted-v0")
        self.assertIn("VelocityWeighted", spec.kwargs["rsl_rl_cfg_entry_point"])

        from isaaclab_ext.a1_locomotion.pace_dreamwaq_reference_env_cfg import (
            GogoA1PaceDreamWaQReferenceEnvCfg,
            GogoA1PaceDreamWaQReferenceVelocityWeightedEnvCfg,
        )

        reference = GogoA1PaceDreamWaQReferenceEnvCfg()
        cfg = GogoA1PaceDreamWaQReferenceVelocityWeightedEnvCfg()
        self.assertEqual(cfg.rewards.track_lin_vel_xy_exp.weight, 2.0)
        self.assertEqual(cfg.rewards.track_ang_vel_z_exp.weight, 1.0)
        self.assertEqual(cfg.rewards.flat_orientation_l2.weight, reference.rewards.flat_orientation_l2.weight)
        self.assertEqual(cfg.rewards.action_smoothness.weight, reference.rewards.action_smoothness.weight)

    def test_runtime_and_gui_default_to_pure_reference_task(self) -> None:
        root = Path(__file__).resolve().parents[1]
        runtime_source = (root / "runtime_control.ps1").read_text(encoding="utf-8")
        gui_source = (root / "model_inference_gui.py").read_text(encoding="utf-8")

        self.assertIn("$Task = 'Gogo-A1-PACE-DreamWaQ-Reference-v0'", runtime_source)
        self.assertIn('"Reference DreamWaQ GUI": "Gogo-A1-PACE-DreamWaQ-Reference-Play-v0"', gui_source)

    def test_action_smoothness_does_not_carry_previous_episode(self) -> None:
        from isaaclab_ext.a1_locomotion import mdp as gogo_mdp

        previous = torch.tensor([[0.4, 0.0], [0.2, 0.0]])
        current = torch.tensor([[0.5, 0.0], [0.5, 0.0]])
        env = SimpleNamespace(
            action_manager=SimpleNamespace(action=current, prev_action=torch.zeros_like(current)),
            _gogo_prev_prev_action=previous,
        )

        value = gogo_mdp.action_smoothness_l2(env)

        self.assertTrue(torch.equal(value, torch.tensor([0.25, 0.25])))

    def test_dreamwaq_joint_acc_uses_policy_step_interval(self) -> None:
        from isaaclab_ext.a1_locomotion import mdp as gogo_mdp

        velocity = torch.ones(2, 3)
        asset = SimpleNamespace(data=SimpleNamespace(joint_vel=velocity))
        env = SimpleNamespace(
            scene={"robot": asset},
            step_dt=0.02,
            episode_length_buf=torch.tensor([1, 1]),
        )
        first = gogo_mdp.dreamwaq_joint_acc_l2(env)
        velocity.mul_(3.0)
        env.episode_length_buf[:] = 2
        second = gogo_mdp.dreamwaq_joint_acc_l2(env)

        self.assertTrue(torch.equal(first, torch.zeros(2)))
        self.assertTrue(torch.allclose(second, torch.full((2,), 3 * (2.0 / 0.02) ** 2)))
