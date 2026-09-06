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
)
from isaaclab_ext.a1_locomotion.pace_dreamwaq_mixed_terrain_env_cfg import (  # noqa: E402
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg,
)
from isaaclab_ext.a1_locomotion import mdp as gogo_mdp  # noqa: E402
from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import GogoA1PaceDreamWaQAMPRunnerCfg  # noqa: E402


TRAIN_TASK = "Gogo-A1-PACE-DreamWaQ-AMP-v0"
PLAY_TASK = "Gogo-A1-PACE-DreamWaQ-AMP-Play-v0"


class DreamWaQAMPEnvironmentCfgTest(unittest.TestCase):
    def test_amp_branch_preserves_task_safety_and_removes_manual_style_terms(self) -> None:
        base = GogoA1PaceDreamWaQPaperRewardsMixedTerrainEnvCfg()
        amp = GogoA1PaceDreamWaQAMPEnvCfg()

        self.assertEqual(amp.rewards.track_lin_vel_xy_exp.weight, 1.0)
        self.assertEqual(amp.rewards.track_ang_vel_z_exp.weight, 0.5)
        self.assertEqual(amp.rewards.dof_pos_limits.weight, -10.0)
        self.assertIsNone(amp.rewards.hip_joint_deviation)
        self.assertIsNone(amp.rewards.standing_hip_joint_deviation)
        self.assertEqual(amp.commands.base_velocity.resampling_time_range, (10.0, 10.0))
        self.assertEqual(amp.scene.terrain.max_init_terrain_level, 1)
        self.assertEqual(base.rewards.hip_joint_deviation.weight, -0.05)
        self.assertIs(base.rewards.hip_joint_deviation.func, gogo_mdp.moving_hip_deviation_low_terrain_l1)
        self.assertEqual(base.rewards.track_lin_vel_xy_exp.weight, 1.25)

    def test_amp_branch_has_twenty_percent_explicit_flat_style_tiles(self) -> None:
        cfg = GogoA1PaceDreamWaQAMPEnvCfg()
        terrains = cfg.scene.terrain.terrain_generator.sub_terrains

        self.assertEqual(terrains["flat"].proportion, 0.20)
        self.assertAlmostEqual(sum(term.proportion for term in terrains.values()), 1.0)
        self.assertAlmostEqual(terrains["pyramid_stairs"].proportion, 0.28)
        self.assertAlmostEqual(terrains["pyramid_stairs_inv"].proportion, 0.28)
        self.assertAlmostEqual(terrains["boxes"].proportion, 0.08)
        self.assertAlmostEqual(terrains["random_rough"].proportion, 0.08)
        self.assertAlmostEqual(terrains["hf_pyramid_slope"].proportion, 0.04)
        self.assertAlmostEqual(terrains["hf_pyramid_slope_inv"].proportion, 0.04)

    def test_play_branch_uses_same_motion_contract_without_training_randomization(self) -> None:
        cfg = GogoA1PaceDreamWaQAMPPlayEnvCfg()

        self.assertEqual(cfg.rewards.track_lin_vel_xy_exp.weight, 1.0)
        self.assertIsNone(cfg.rewards.hip_joint_deviation)
        self.assertIsNone(cfg.rewards.standing_hip_joint_deviation)
        self.assertFalse(cfg.observations.policy.enable_corruption)
        self.assertFalse(cfg.observations.critic.enable_corruption)

    def test_amp_tasks_are_registered_without_replacing_the_base_task(self) -> None:
        train = gym.spec(TRAIN_TASK)
        play = gym.spec(PLAY_TASK)
        base = gym.spec("Gogo-A1-PACE-DreamWaQ-PaperRewards-MixedTerrain-v0")

        self.assertTrue(train.kwargs["env_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQAMPEnvCfg"))
        self.assertTrue(play.kwargs["env_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQAMPPlayEnvCfg"))
        self.assertTrue(train.kwargs["rsl_rl_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQAMPRunnerCfg"))
        self.assertIn("MixedTerrainEnvCfg", base.kwargs["env_cfg_entry_point"])

    def test_amp_runner_uses_custom_runner_algorithm_and_reviewed_manifest(self) -> None:
        cfg = GogoA1PaceDreamWaQAMPRunnerCfg()

        self.assertEqual(cfg.class_name, "DreamWaQAMPOnPolicyRunner")
        self.assertEqual(cfg.algorithm.class_name, "DreamWaQAMPPPO")
        self.assertEqual(cfg.algorithm.amp_max_weight, 0.02)
        self.assertTrue(Path(cfg.algorithm.amp_manifest_path).is_file())
        self.assertTrue(cfg.algorithm.amp_manifest_path.endswith("a1_pace_mpc_v1\\manifest.json"))

    def test_amp_observation_groups_have_the_speed_agnostic_contract(self) -> None:
        cfg = GogoA1PaceDreamWaQAMPEnvCfg()

        term_names = [
            name for name, value in vars(cfg.observations.amp_state).items()
            if isinstance(value, ObservationTermCfg)
        ]
        self.assertEqual(term_names, ["joint_pos", "foot_pos_body", "base_ang_vel"])
        self.assertFalse(cfg.observations.amp_state.enable_corruption)
        self.assertFalse(cfg.observations.amp_style.enable_corruption)
        self.assertFalse(cfg.observations.amp_gate.enable_corruption)
        self.assertIs(cfg.observations.amp_style.style.func, gogo_mdp.amp_style_id)
        self.assertIs(cfg.observations.amp_gate.gate.func, gogo_mdp.amp_style_gate)

    def test_amp_style_assignment_covers_all_supported_command_families(self) -> None:
        commands = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.6, 0.0, 0.0],
            [0.9, 0.0, 0.0],
            [-0.3, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, -0.2, 0.0],
            [0.0, 0.0, 0.6],
            [0.0, 0.0, -0.6],
            [0.3, 0.15, 0.3],
            [0.3, -0.15, -0.3],
        ])

        styles = gogo_mdp.amp_style_ids_from_commands(commands)

        self.assertEqual(styles.tolist(), list(range(1, 12)))

    def test_non_flat_samples_never_receive_amp_reward(self) -> None:
        styles = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        flat = torch.tensor([True, False, True, False])

        gate = gogo_mdp.amp_gate_from_style_and_terrain(styles, flat)

        self.assertEqual(gate.tolist(), [1.0, 0.0, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
