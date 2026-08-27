from __future__ import annotations

import os
from pathlib import Path
import unittest

import gymnasium as gym


SNAPSHOT_ROOT = Path(r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot")
PACE_ROOT = SNAPSHOT_ROOT / "pace-sim2real"
PACE_MANIFEST = PACE_ROOT / "logs/pace/a1/26_08_13_14-55-03/a1_pace_fit_manifest.posthoc.json"
EXPECTED_MEAN_SHA256 = "b2a0b709ffa74ff745d58e43034deaa7692458eacb20a1524cc7cb7ba9b41287"

os.environ["A1_PACE_REPOSITORY_ROOT"] = str(PACE_ROOT)
os.environ["A1_PACE_FIT_MANIFEST"] = str(PACE_MANIFEST)

from tests.pace_test_app import simulation_app  # noqa: E402,F401

from isaaclab_ext.a1_locomotion.pace_dreamwaq_env_cfg import (  # noqa: E402
    GogoA1PaceDreamWaQFlatStartEnvCfg,
    GogoA1PaceDreamWaQForwardEnvCfg,
    GogoA1PaceDreamWaQMidRoughEnvCfg,
    GogoA1PaceDreamWaQMidRoughEnvCfg_PLAY,
    GogoA1PaceDreamWaQRoughGeoEnvCfg,
    GogoA1PaceDreamWaQRoughGeoEnvCfg_PLAY,
    GogoA1PaceDreamWaQFlatStartFixedScaleEnvCfg,
)
from isaaclab_ext.a1_locomotion import mdp as gogo_mdp  # noqa: E402
from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    GogoA1PaceDreamWaQFlatStartPPORunnerCfg,
    GogoA1PaceDreamWaQForwardPPORunnerCfg,
    GogoA1PaceDreamWaQMidRoughPPORunnerCfg,
    GogoA1PaceDreamWaQRoughGeoPPORunnerCfg,
    GogoA1PaceDreamWaQFlatStartFixedScalePPORunnerCfg,
    GogoA1PaceDreamWaQFlatStartOnlineRMSPPORunnerCfg,
)


class PaceDreamWaQEnvironmentCfgTest(unittest.TestCase):
    def test_online_rms_and_fixed_scale_ablation_contracts(self) -> None:
        online = GogoA1PaceDreamWaQFlatStartOnlineRMSPPORunnerCfg()
        fixed = GogoA1PaceDreamWaQFlatStartFixedScalePPORunnerCfg()
        fixed_env = GogoA1PaceDreamWaQFlatStartFixedScaleEnvCfg()

        self.assertTrue(online.policy.actor_obs_normalization)
        self.assertTrue(online.policy.critic_obs_normalization)
        self.assertTrue(online.policy.velocity_target_normalization)
        self.assertFalse(fixed.policy.actor_obs_normalization)
        self.assertFalse(fixed.policy.critic_obs_normalization)
        self.assertFalse(fixed.policy.velocity_target_normalization)
        self.assertEqual(fixed_env.observations.policy.base_ang_vel.scale, 0.25)
        self.assertEqual(fixed_env.observations.policy.velocity_commands.scale, (2.0, 2.0, 0.25))
        self.assertEqual(fixed_env.observations.policy.joint_vel.scale, 0.05)
        self.assertEqual(fixed_env.observations.critic.base_lin_vel.scale, 2.0)
        self.assertEqual(fixed_env.pace_mean_sha256, EXPECTED_MEAN_SHA256)

    def test_flatstart_keeps_commanded_stuck_disabled_until_walking_exists(self) -> None:
        cfg = GogoA1PaceDreamWaQFlatStartEnvCfg()

        self.assertEqual(cfg.rewards.commanded_stuck.weight, 0.0)
        self.assertEqual(cfg.rewards.forward_velocity.weight, 0.0)
        self.assertEqual(cfg.rewards.termination_penalty.weight, 0.0)
        self.assertEqual(cfg.rewards.commanded_stuck.params["min_command_x"], 0.18)
        self.assertEqual(cfg.rewards.commanded_stuck.params["min_speed_x"], 0.06)

    def test_flatstart_has_continuous_planar_and_yaw_velocity_progress_rewards(self) -> None:
        cfg = GogoA1PaceDreamWaQFlatStartEnvCfg()

        self.assertEqual(cfg.rewards.pace_planar_velocity_progress.weight, 0.20)
        self.assertEqual(cfg.rewards.pace_yaw_velocity_progress.weight, 0.10)
        self.assertEqual(cfg.rewards.pace_planar_velocity_progress.params["max_speed"], 0.65)
        self.assertEqual(cfg.rewards.pace_yaw_velocity_progress.params["max_yaw_rate"], 0.60)
        self.assertEqual(cfg.rewards.commanded_stuck.weight, 0.0)

    def test_flatstart_samples_full_direction_command_ranges(self) -> None:
        cfg = GogoA1PaceDreamWaQFlatStartEnvCfg()

        self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_x, (-0.30, 0.65))
        self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_y, (-0.25, 0.25))
        self.assertEqual(cfg.commands.base_velocity.ranges.ang_vel_z, (-0.60, 0.60))
        self.assertAlmostEqual(cfg.commands.base_velocity.rel_standing_envs, 0.10)

    def test_flatstart_pure_yaw_uses_yaw_progress_and_swing_rewards(self) -> None:
        cfg = GogoA1PaceDreamWaQFlatStartEnvCfg()

        self.assertIs(cfg.rewards.feet_air_time.func, gogo_mdp.commanded_feet_air_time_reward)
        self.assertIs(cfg.rewards.pace_yaw_velocity_progress.func, gogo_mdp.gait_gated_commanded_yaw_velocity_reward)
        self.assertEqual(cfg.rewards.pace_yaw_velocity_progress.params["max_yaw_rate"], 0.60)
        self.assertEqual(cfg.rewards.pace_pure_yaw_swing_clearance.weight, 0.25)
        self.assertEqual(cfg.rewards.track_ang_vel_z_exp.params["std"], 0.30)
        self.assertEqual(cfg.rewards.pace_foot_slide.weight, -0.05)

    def assert_pace_contract(self, cfg) -> None:
        self.assertAlmostEqual(cfg.sim.dt, 0.002, places=12)
        self.assertEqual(cfg.decimation, 10)
        self.assertAlmostEqual(cfg.sim.dt * cfg.decimation, 0.02, places=12)
        self.assertEqual(set(cfg.scene.robot.actuators), {"base_legs"})
        self.assertEqual(cfg.scene.robot.actuators["base_legs"].class_type.__name__, "PaceDCMotor")
        self.assertIsNone(cfg.events.actuator_gains)
        self.assertEqual(cfg.pace_mean_sha256, EXPECTED_MEAN_SHA256)

    def test_flat_start_uses_official_pace_on_plane(self) -> None:
        cfg = GogoA1PaceDreamWaQFlatStartEnvCfg()

        self.assert_pace_contract(cfg)
        self.assertEqual(cfg.scene.terrain.terrain_type, "plane")
        self.assertIsNone(cfg.scene.terrain.terrain_generator)

    def test_forward_keeps_dreamwaq_terrain_with_pace(self) -> None:
        cfg = GogoA1PaceDreamWaQForwardEnvCfg()

        self.assert_pace_contract(cfg)
        self.assertIsNotNone(cfg.scene.terrain.terrain_generator)

    def test_midrough_keeps_generated_curriculum(self) -> None:
        cfg = GogoA1PaceDreamWaQMidRoughEnvCfg()

        self.assert_pace_contract(cfg)
        self.assertEqual(cfg.scene.terrain.terrain_type, "generator")
        self.assertIsNotNone(cfg.scene.terrain.terrain_generator)
        self.assertTrue(cfg.scene.terrain.terrain_generator.curriculum)

    def test_all_train_and_play_tasks_are_registered_to_pace_configs(self) -> None:
        expected = {
            "Gogo-A1-PACE-DreamWaQ-FlatStart-v0": "GogoA1PaceDreamWaQFlatStartEnvCfg",
            "Gogo-A1-PACE-DreamWaQ-FlatStart-Play-v0": "GogoA1PaceDreamWaQFlatStartEnvCfg_PLAY",
            "Gogo-A1-PACE-DreamWaQ-Forward-v0": "GogoA1PaceDreamWaQForwardEnvCfg",
            "Gogo-A1-PACE-DreamWaQ-Forward-Play-v0": "GogoA1PaceDreamWaQForwardEnvCfg_PLAY",
            "Gogo-A1-PACE-DreamWaQ-MidRough-v0": "GogoA1PaceDreamWaQMidRoughEnvCfg",
            "Gogo-A1-PACE-DreamWaQ-MidRough-Play-v0": "GogoA1PaceDreamWaQMidRoughEnvCfg_PLAY",
            "Gogo-A1-PACE-DreamWaQ-RoughGeo-v0": "GogoA1PaceDreamWaQRoughGeoEnvCfg",
            "Gogo-A1-PACE-DreamWaQ-RoughGeo-Play-v0": "GogoA1PaceDreamWaQRoughGeoEnvCfg_PLAY",
            "Gogo-A1-PACE-DreamWaQ-FlatStart-OnlineRMS-v0": "GogoA1PaceDreamWaQFlatStartEnvCfg",
            "Gogo-A1-PACE-DreamWaQ-FlatStart-FixedScale-v0": "GogoA1PaceDreamWaQFlatStartFixedScaleEnvCfg",
        }

        for task_id, env_class in expected.items():
            spec = gym.spec(task_id)
            self.assertEqual(spec.kwargs["env_cfg_entry_point"], f"isaaclab_ext.a1_locomotion.pace_dreamwaq_env_cfg:{env_class}")

    def test_pace_runner_aliases_use_separate_experiment_names(self) -> None:
        expected = {
            GogoA1PaceDreamWaQFlatStartPPORunnerCfg: "gogo_a1_pace_dreamwaq_flat_start_v0",
            GogoA1PaceDreamWaQForwardPPORunnerCfg: "gogo_a1_pace_dreamwaq_forward_v0",
            GogoA1PaceDreamWaQMidRoughPPORunnerCfg: "gogo_a1_pace_dreamwaq_midrough_v0",
            GogoA1PaceDreamWaQRoughGeoPPORunnerCfg: "gogo_a1_pace_dreamwaq_roughgeo_v0",
        }

        for runner_type, experiment_name in expected.items():
            self.assertEqual(runner_type().experiment_name, experiment_name)

    def test_roughgeo_keeps_full_dreamwaq_terrain(self) -> None:
        cfg = GogoA1PaceDreamWaQRoughGeoEnvCfg()

        self.assert_pace_contract(cfg)
        self.assertEqual(cfg.scene.terrain.terrain_type, "generator")
        self.assertIsNotNone(cfg.scene.terrain.terrain_generator)
        self.assertTrue(cfg.scene.terrain.terrain_generator.curriculum)

    def test_terrain_play_configs_keep_a_small_generated_terrain(self) -> None:
        for cfg in (GogoA1PaceDreamWaQMidRoughEnvCfg_PLAY(), GogoA1PaceDreamWaQRoughGeoEnvCfg_PLAY()):
            self.assertEqual(cfg.scene.terrain.terrain_type, "generator")
            self.assertIsNotNone(cfg.scene.terrain.terrain_generator)
            self.assertFalse(cfg.scene.terrain.terrain_generator.curriculum)
            self.assertLessEqual(cfg.scene.terrain.terrain_generator.num_rows, 5)
            self.assertLessEqual(cfg.scene.terrain.terrain_generator.num_cols, 5)


if __name__ == "__main__":
    unittest.main()
