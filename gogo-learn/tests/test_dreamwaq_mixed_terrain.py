from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import gymnasium as gym
import torch

SNAPSHOT_ROOT = Path(r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot")
PACE_ROOT = SNAPSHOT_ROOT / "pace-sim2real"
PACE_MANIFEST = PACE_ROOT / "logs/pace/a1/26_08_13_14-55-03/a1_pace_fit_manifest.posthoc.json"
os.environ["A1_PACE_REPOSITORY_ROOT"] = str(PACE_ROOT)
os.environ["A1_PACE_FIT_MANIFEST"] = str(PACE_MANIFEST)

from tests.pace_test_app import simulation_app  # noqa: E402,F401

from isaaclab.managers import SceneEntityCfg  # noqa: E402
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as velocity_mdp  # noqa: E402
from isaaclab_ext.a1_locomotion import mdp as gogo_mdp  # noqa: E402
from isaaclab_ext.a1_locomotion.pace_dreamwaq_minimal_env_cfg import (  # noqa: E402
    GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg,
)
from isaaclab_ext.a1_locomotion.pace_dreamwaq_mixed_terrain_env_cfg import (  # noqa: E402
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg,
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainPlayEnvCfg,
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3EnvCfg,
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PlayEnvCfg,
)
from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    GogoA1PaceDreamWaQPaperRewardsFullSpeedPPORunnerCfg,
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainPPORunnerCfg,
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PPORunnerCfg,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_TASK = "Gogo-A1-PACE-DreamWaQ-PaperRewards-MixedTerrain-v0"
PLAY_TASK = "Gogo-A1-PACE-DreamWaQ-PaperRewards-MixedTerrain-Play-v0"
INIT_LEVEL3_TRAIN_TASK = "Gogo-A1-PACE-DreamWaQ-PaperRewards-MixedTerrain-InitLevel3-v0"
INIT_LEVEL3_PLAY_TASK = "Gogo-A1-PACE-DreamWaQ-PaperRewards-MixedTerrain-InitLevel3-Play-v0"


class MixedTerrainEnvironmentCfgTest(unittest.TestCase):
    @staticmethod
    def _height_reward_env(root_heights: list[float], terrain_heights: list[list[float]]):
        root_pos_w = torch.zeros(len(root_heights), 3, dtype=torch.float32)
        root_pos_w[:, 2] = torch.tensor(root_heights, dtype=torch.float32)
        ray_hits_w = torch.zeros(len(root_heights), len(terrain_heights[0]), 3, dtype=torch.float32)
        ray_hits_w[..., 2] = torch.tensor(terrain_heights, dtype=torch.float32)
        return SimpleNamespace(
            scene={
                "robot": SimpleNamespace(data=SimpleNamespace(root_pos_w=root_pos_w)),
                "base_height_scanner": SimpleNamespace(data=SimpleNamespace(ray_hits_w=ray_hits_w)),
            }
        )

    def test_base_height_reward_uses_a_separate_reference_sized_local_scan(self) -> None:
        cfg = GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg()
        terrain_scanner = cfg.scene.height_scanner
        base_height_scanner = cfg.scene.base_height_scanner

        self.assertEqual(terrain_scanner.pattern_cfg.size, [1.6, 1.0])
        self.assertEqual(terrain_scanner.pattern_cfg.resolution, 0.1)
        self.assertEqual(base_height_scanner.pattern_cfg.size, [0.3, 0.3])
        self.assertEqual(base_height_scanner.pattern_cfg.resolution, 0.05)
        ray_starts, _ = base_height_scanner.pattern_cfg.func(base_height_scanner.pattern_cfg, "cpu")
        self.assertEqual(ray_starts.shape, (49, 3))
        self.assertIs(cfg.rewards.base_height_l2.func, gogo_mdp.finite_base_height_l2)
        self.assertEqual(cfg.rewards.base_height_l2.params["sensor_cfg"].name, "base_height_scanner")

    def test_base_height_reward_matches_the_finite_local_height_mean(self) -> None:
        env = self._height_reward_env([0.50], [[0.05, 0.10, 0.15]])

        penalty = gogo_mdp.finite_base_height_l2(
            env,
            target_height=0.36,
            asset_cfg=SceneEntityCfg("robot"),
            sensor_cfg=SceneEntityCfg("base_height_scanner"),
        )

        self.assertTrue(torch.allclose(penalty, torch.tensor([0.0016]), atol=1.0e-7))

    def test_base_height_reward_ignores_nonfinite_local_height_samples(self) -> None:
        env = self._height_reward_env([0.56], [[0.10, float("inf"), float("nan"), 0.30]])

        penalty = gogo_mdp.finite_base_height_l2(
            env,
            target_height=0.36,
            asset_cfg=SceneEntityCfg("robot"),
            sensor_cfg=SceneEntityCfg("base_height_scanner"),
        )

        self.assertTrue(torch.isfinite(penalty).all())
        self.assertTrue(torch.allclose(penalty, torch.zeros(1), atol=1.0e-7))

    def test_base_height_reward_is_zero_when_all_local_height_samples_are_invalid(self) -> None:
        env = self._height_reward_env([0.42], [[float("inf"), float("nan"), float("-inf")]])

        penalty = gogo_mdp.finite_base_height_l2(
            env,
            target_height=0.36,
            asset_cfg=SceneEntityCfg("robot"),
            sensor_cfg=SceneEntityCfg("base_height_scanner"),
        )

        self.assertTrue(torch.isfinite(penalty).all())
        self.assertTrue(torch.equal(penalty, torch.zeros(1)))

    def test_terrain_curriculum_requires_safe_translation_and_keeps_nontranslation_neutral(self) -> None:
        num_envs = 5
        terrain_levels = torch.full((num_envs,), 2, dtype=torch.long)
        updates = {}

        def update_env_origins(env_ids, move_up, move_down):
            updates["env_ids"] = env_ids.clone()
            updates["move_up"] = move_up.clone()
            updates["move_down"] = move_down.clone()
            terrain_levels[env_ids] += move_up.long() - move_down.long()

        terrain = SimpleNamespace(
            terrain_levels=terrain_levels,
            terrain_origins=torch.zeros(1),
            cfg=SimpleNamespace(terrain_generator=SimpleNamespace(size=(8.0, 8.0))),
            update_env_origins=update_env_origins,
        )
        root_pos_w = torch.tensor(
            [
                [5.0, 0.0, 0.4],
                [5.0, 0.0, 0.4],
                [0.2, 0.0, 0.4],
                [0.0, 0.0, 0.4],
                [0.0, 0.0, 0.4],
            ]
        )
        commands = torch.tensor(
            [
                [0.5, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.0, 0.0, 0.8],
                [0.0, 0.0, 0.0],
            ]
        )

        class Scene(dict):
            pass

        scene = Scene({"robot": SimpleNamespace(data=SimpleNamespace(root_pos_w=root_pos_w))})
        scene.terrain = terrain
        scene.env_origins = torch.zeros(num_envs, 3)
        env = SimpleNamespace(
            scene=scene,
            command_manager=SimpleNamespace(get_command=lambda _: commands),
            reset_terminated=torch.tensor([False, True, False, False, False]),
            reset_time_outs=torch.tensor([True, False, True, True, True]),
            max_episode_length_s=20.0,
            device="cpu",
            _gogo_public_like_terrain_curriculum_started=True,
        )

        gogo_mdp.terrain_levels_vel_public_init_guard(env, torch.arange(num_envs))

        self.assertEqual(updates["move_up"].tolist(), [True, False, False, False, False])
        self.assertEqual(updates["move_down"].tolist(), [False, True, False, False, False])

    def test_moving_hip_deviation_is_disabled_from_terrain_level_two(self) -> None:
        joint_pos = torch.tensor([[0.2, -0.1]] * 5)
        default_joint_pos = torch.zeros_like(joint_pos)
        commands = torch.tensor(
            [
                [0.2, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        )

        class Scene(dict):
            pass

        scene = Scene(
            {
                "robot": SimpleNamespace(
                    data=SimpleNamespace(joint_pos=joint_pos, default_joint_pos=default_joint_pos)
                )
            }
        )
        scene.terrain = SimpleNamespace(terrain_levels=torch.tensor([0, 1, 2, 4, 0]))
        env = SimpleNamespace(
            scene=scene,
            command_manager=SimpleNamespace(get_command=lambda _: commands),
        )

        penalty = gogo_mdp.moving_hip_deviation_low_terrain_l1(
            env,
            command_name="base_velocity",
            max_active_terrain_level=1,
            command_threshold=0.05,
            asset_cfg=SimpleNamespace(name="robot", joint_ids=[0, 1]),
        )

        torch.testing.assert_close(penalty, torch.tensor([0.3, 0.3, 0.0, 0.0, 0.0]))

    def test_init_level3_only_changes_initial_level_bound(self) -> None:
        base = GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg()
        level3 = GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3EnvCfg()

        self.assertEqual(level3.scene.terrain.max_init_terrain_level, 3)
        self.assertTrue(level3.scene.terrain.terrain_generator.curriculum)
        self.assertEqual(level3.scene.terrain.terrain_generator.num_rows, 10)
        self.assertEqual(level3.scene.terrain.terrain_generator.num_cols, 20)
        self.assertEqual(level3.curriculum.terrain_levels.func, base.curriculum.terrain_levels.func)
        self.assertEqual(level3.scene.terrain.terrain_generator.difficulty_range, (0.0, 1.0))

    def test_init_level3_long_training_disables_hip_deviation_terms(self) -> None:
        cfg = GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3EnvCfg()

        self.assertIsNone(cfg.rewards.hip_joint_deviation)
        self.assertIsNone(cfg.rewards.standing_hip_joint_deviation)
        self.assertEqual(cfg.scene.terrain.max_init_terrain_level, 3)
        self.assertIs(cfg.curriculum.terrain_levels.func, gogo_mdp.terrain_levels_vel_public_init_guard)

    def test_init_level3_play_disables_curriculum_like_base_play(self) -> None:
        cfg = GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PlayEnvCfg()

        self.assertFalse(cfg.scene.terrain.terrain_generator.curriculum)
        self.assertIsNone(cfg.scene.terrain.max_init_terrain_level)
        self.assertIsNone(cfg.curriculum.terrain_levels)

    def test_training_reuses_public_dreamwaq_mixed_terrain_contract(self) -> None:
        cfg = GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg()
        generator = cfg.scene.terrain.terrain_generator

        self.assertEqual(cfg.scene.terrain.terrain_type, "generator")
        self.assertIsNotNone(generator)
        self.assertEqual(generator.num_rows, 10)
        self.assertEqual(generator.num_cols, 20)
        self.assertTrue(generator.curriculum)
        self.assertEqual(generator.difficulty_range, (0.0, 1.0))
        self.assertEqual(generator.size, (8.0, 8.0))
        self.assertEqual(cfg.scene.terrain.max_init_terrain_level, 1)
        expected_proportions = {
            "pyramid_stairs": 0.35,
            "pyramid_stairs_inv": 0.35,
            "boxes": 0.10,
            "random_rough": 0.10,
            "hf_pyramid_slope": 0.05,
            "hf_pyramid_slope_inv": 0.05,
        }
        self.assertEqual(
            {name: terrain.proportion for name, terrain in generator.sub_terrains.items()},
            expected_proportions,
        )
        self.assertAlmostEqual(sum(expected_proportions.values()), 1.0)
        self.assertEqual(generator.sub_terrains["random_rough"].noise_range, (0.02, 0.10))
        self.assertEqual(generator.sub_terrains["hf_pyramid_slope"].slope_range, (0.0, 0.4))
        self.assertEqual(generator.sub_terrains["hf_pyramid_slope_inv"].slope_range, (0.0, 0.4))
        self.assertEqual(generator.sub_terrains["pyramid_stairs"].step_height_range, (0.05, 0.23))
        self.assertEqual(generator.sub_terrains["pyramid_stairs_inv"].step_height_range, (0.05, 0.23))
        self.assertEqual(generator.sub_terrains["boxes"].grid_height_range, (0.05, 0.2))
        self.assertIs(cfg.curriculum.terrain_levels.func, gogo_mdp.terrain_levels_vel_public_init_guard)

    def test_training_changes_only_command_envelope_duration_and_linear_tracking_width(self) -> None:
        baseline = GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg()
        mixed = GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg()

        baseline_rewards = {
            name: term.weight
            for name, term in vars(baseline.rewards).items()
            if term is not None and term.weight != 0.0
        }
        mixed_rewards = {
            name: term.weight
            for name, term in vars(mixed.rewards).items()
            if term is not None and term.weight != 0.0
        }
        for added_reward in ("dof_pos_limits", "hip_joint_deviation", "standing_hip_joint_deviation"):
            mixed_rewards.pop(added_reward, None)
        self.assertEqual(baseline_rewards["track_lin_vel_xy_exp"], 1.0)
        self.assertEqual(mixed_rewards["track_lin_vel_xy_exp"], 1.25)
        mixed_rewards["track_lin_vel_xy_exp"] = baseline_rewards["track_lin_vel_xy_exp"]
        self.assertEqual(mixed_rewards, baseline_rewards)
        self.assertEqual(baseline.rewards.track_lin_vel_xy_exp.params["std"], 0.5)
        self.assertEqual(mixed.rewards.track_lin_vel_xy_exp.params["std"], 0.35)
        self.assertEqual(
            mixed.rewards.track_ang_vel_z_exp.params["std"],
            baseline.rewards.track_ang_vel_z_exp.params["std"],
        )
        baseline_command = baseline.commands.base_velocity.to_dict()
        mixed_command = mixed.commands.base_velocity.to_dict()
        baseline_ranges = baseline_command.pop("ranges")
        mixed_ranges = mixed_command.pop("ranges")
        baseline_resampling = baseline_command.pop("resampling_time_range")
        mixed_resampling = mixed_command.pop("resampling_time_range")
        self.assertEqual(baseline_resampling, (4.0, 7.0))
        self.assertEqual(mixed_resampling, (10.0, 10.0))
        self.assertEqual(baseline_ranges["lin_vel_x"], (-0.30, 0.65))
        self.assertEqual(baseline_ranges["lin_vel_y"], (-0.25, 0.25))
        self.assertEqual(baseline_ranges["ang_vel_z"], (-0.60, 0.60))
        self.assertEqual(mixed_ranges["lin_vel_x"], (-0.60, 1.00))
        self.assertEqual(mixed_ranges["lin_vel_y"], (-0.40, 0.40))
        self.assertEqual(mixed_ranges["ang_vel_z"], (-1.00, 1.00))
        for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
            baseline_ranges.pop(name)
            mixed_ranges.pop(name)
        self.assertEqual(mixed_ranges, baseline_ranges)
        self.assertEqual(mixed_command, baseline_command)
        self.assertEqual(mixed.events.to_dict(), baseline.events.to_dict())
        self.assertEqual(mixed.observations.to_dict(), baseline.observations.to_dict())

    def test_training_restores_the_public_a1_soft_joint_limit_penalty(self) -> None:
        baseline = GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg()
        mixed = GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg()

        self.assertIsNone(baseline.rewards.dof_pos_limits)
        self.assertIsNotNone(mixed.rewards.dof_pos_limits)
        self.assertIs(mixed.rewards.dof_pos_limits.func, velocity_mdp.joint_pos_limits)
        self.assertEqual(mixed.rewards.dof_pos_limits.weight, -10.0)
        self.assertEqual(mixed.scene.robot.soft_joint_pos_limit_factor, 0.9)

    def test_training_keeps_small_moving_hip_constraint_only_below_level_two(self) -> None:
        baseline = GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg()
        mixed = GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg()

        self.assertIsNone(getattr(baseline.rewards, "hip_joint_deviation", None))
        self.assertIsNone(getattr(baseline.rewards, "standing_hip_joint_deviation", None))
        moving = getattr(mixed.rewards, "hip_joint_deviation", None)
        standing = getattr(mixed.rewards, "standing_hip_joint_deviation", None)
        self.assertIsNotNone(moving)
        self.assertIsNotNone(standing)
        self.assertIs(moving.func, gogo_mdp.moving_hip_deviation_low_terrain_l1)
        self.assertEqual(moving.weight, -0.05)
        self.assertEqual(moving.params["asset_cfg"].joint_names, ".*_hip_joint")
        self.assertEqual(moving.params["max_active_terrain_level"], 1)
        self.assertEqual(moving.params["command_threshold"], 0.05)
        self.assertIs(standing.func, gogo_mdp.stand_still_joint_deviation_penalty)
        self.assertEqual(standing.weight, -0.4)
        self.assertEqual(standing.params["asset_cfg"].joint_names, ".*_hip_joint")

    def test_play_keeps_all_terrain_families_without_curriculum_or_randomization(self) -> None:
        cfg = GogoA1PaceDreamWaQPaperRewardsMixedTerrainPlayEnvCfg()
        generator = cfg.scene.terrain.terrain_generator

        self.assertEqual(generator.num_rows, 5)
        self.assertEqual(generator.num_cols, 5)
        self.assertFalse(generator.curriculum)
        self.assertIsNone(cfg.scene.terrain.max_init_terrain_level)
        self.assertEqual(set(generator.sub_terrains), {
            "pyramid_stairs", "pyramid_stairs_inv", "boxes", "random_rough",
            "hf_pyramid_slope", "hf_pyramid_slope_inv",
        })
        self.assertFalse(cfg.observations.policy.enable_corruption)
        self.assertFalse(cfg.observations.critic.enable_corruption)
        self.assertEqual(cfg.events.add_base_mass.params["mass_distribution_params"], (0.0, 0.0))
        self.assertIsNone(cfg.events.base_external_force_torque)
        self.assertIsNone(cfg.events.push_robot)
        self.assertIsNone(cfg.events.actuator_gains)


class MixedTerrainTaskAndRunnerTest(unittest.TestCase):
    def test_init_level3_tasks_use_the_compatible_mixed_terrain_adapter(self) -> None:
        train_spec = gym.spec(INIT_LEVEL3_TRAIN_TASK)
        play_spec = gym.spec(INIT_LEVEL3_PLAY_TASK)
        runner = GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PPORunnerCfg()
        baseline = GogoA1PaceDreamWaQPaperRewardsMixedTerrainPPORunnerCfg()

        self.assertTrue(train_spec.kwargs["env_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3EnvCfg"
        ))
        self.assertTrue(play_spec.kwargs["env_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PlayEnvCfg"
        ))
        self.assertTrue(train_spec.kwargs["rsl_rl_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PPORunnerCfg"
        ))
        self.assertEqual(runner.policy.to_dict(), baseline.policy.to_dict())
        self.assertEqual(runner.algorithm.to_dict(), baseline.algorithm.to_dict())
        self.assertEqual(runner.class_name, "DreamWaQOnPolicyRunner")
        self.assertEqual(runner.max_iterations, 500)
        self.assertEqual(runner.save_interval, 25)

    def test_init_level3_launcher_follows_reference_optimizer_resume(self) -> None:
        launcher = (REPO_ROOT / "start_dreamwaq_mixed_terrain_init_level3_training.cmd").read_text(
            encoding="utf-8"
        )

        self.assertIn(INIT_LEVEL3_TRAIN_TASK, launcher)
        self.assertIn("latest-flat-start", launcher)
        self.assertIn("GOGO_LOAD_OPTIMIZER=1", launcher)
        self.assertIn("-Iterations 500", launcher)

    def test_runtime_resolves_latest_flat_checkpoint_alias(self) -> None:
        runtime = (REPO_ROOT / "gogo-learn/runtime_control.ps1").read_text(encoding="utf-8")

        self.assertIn("$FlatStartExperimentRoot", runtime)
        self.assertIn("function Resolve-LatestFlatStartCheckpoint", runtime)
        self.assertIn("latest-flat-start", runtime)
        training_body = runtime.split("function Start-Training", 1)[1].split("function Show-Status", 1)[0]
        self.assertIn("Resolve-RequestedCheckpoint $Checkpoint", training_body)

    def test_train_and_play_tasks_use_the_thin_mixed_terrain_adapter(self) -> None:
        train_spec = gym.spec(TRAIN_TASK)
        play_spec = gym.spec(PLAY_TASK)

        self.assertTrue(train_spec.kwargs["env_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg"
        ))
        self.assertTrue(play_spec.kwargs["env_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQPaperRewardsMixedTerrainPlayEnvCfg"
        ))
        self.assertTrue(train_spec.kwargs["rsl_rl_cfg_entry_point"].endswith(
            ":GogoA1PaceDreamWaQPaperRewardsMixedTerrainPPORunnerCfg"
        ))

    def test_runner_only_changes_experiment_identity_and_iteration_budget(self) -> None:
        baseline = GogoA1PaceDreamWaQPaperRewardsFullSpeedPPORunnerCfg()
        mixed = GogoA1PaceDreamWaQPaperRewardsMixedTerrainPPORunnerCfg()

        self.assertEqual(mixed.experiment_name, "gogo_a1_pace_dreamwaq_paper_rewards_mixed_terrain_v0")
        self.assertEqual(mixed.max_iterations, 500)
        self.assertEqual(mixed.policy.to_dict(), baseline.policy.to_dict())
        self.assertEqual(mixed.algorithm.to_dict(), baseline.algorithm.to_dict())

    def test_launcher_loads_model999_weights_without_flat_optimizer_state(self) -> None:
        launcher = (REPO_ROOT / "start_dreamwaq_mixed_terrain_training.cmd").read_text(encoding="utf-8")

        self.assertIn(TRAIN_TASK, launcher)
        self.assertIn("model_999.pt", launcher)
        self.assertIn("GOGO_LOAD_OPTIMIZER=0", launcher)
        self.assertNotIn("GOGO_LOAD_OPTIMIZER=1", launcher)
        self.assertIn("-Iterations 100", launcher)
        self.assertNotIn("-Iterations 500", launcher)


if __name__ == "__main__":
    unittest.main()
