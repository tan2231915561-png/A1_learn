from __future__ import annotations

from pathlib import Path
import unittest

import gymnasium as gym

from tests.pace_test_app import simulation_app  # noqa: E402,F401

from isaaclab_ext.a1_locomotion import mdp as gogo_mdp  # noqa: E402
from isaaclab_ext.a1_locomotion.pace_dreamwaq_minimal_env_cfg import (  # noqa: E402
    GogoA1PaceDreamWaQMinimalEnvCfg,
    GogoA1PaceDreamWaQMinimalFullSpeedEnvCfg,
    GogoA1PaceDreamWaQMinimalFullSpeedJointPowerEnvCfg,
    GogoA1PaceDreamWaQMinimalFullSpeedJointPowerPlayEnvCfg,
    GogoA1PaceDreamWaQMinimalFullSpeedPlayEnvCfg,
    GogoA1PaceDreamWaQMinimalPlayEnvCfg,
    GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg,
    GogoA1PaceDreamWaQPaperRewardsFullSpeedPlayEnvCfg,
)
from isaaclab_ext.a1_locomotion.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    GogoA1PaceDreamWaQMinimalFullSpeedPPORunnerCfg,
    GogoA1PaceDreamWaQMinimalFullSpeedJointPowerPPORunnerCfg,
    GogoA1PaceDreamWaQMinimalPPORunnerCfg,
    GogoA1PaceDreamWaQPaperRewardsFullSpeedPPORunnerCfg,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_TASK = "Gogo-A1-PACE-DreamWaQ-Minimal-FromScratch-v0"
PLAY_TASK = "Gogo-A1-PACE-DreamWaQ-Minimal-FromScratch-Play-v0"
FULL_SPEED_TASK = "Gogo-A1-PACE-DreamWaQ-Minimal-FullSpeed-v0"
FULL_SPEED_PLAY_TASK = "Gogo-A1-PACE-DreamWaQ-Minimal-FullSpeed-Play-v0"
JOINT_POWER_TASK = "Gogo-A1-PACE-DreamWaQ-Minimal-FullSpeed-JointPower-v0"
JOINT_POWER_PLAY_TASK = "Gogo-A1-PACE-DreamWaQ-Minimal-FullSpeed-JointPower-Play-v0"
PAPER_REWARDS_TASK = "Gogo-A1-PACE-DreamWaQ-PaperRewards-FullSpeed-v0"
PAPER_REWARDS_PLAY_TASK = "Gogo-A1-PACE-DreamWaQ-PaperRewards-FullSpeed-Play-v0"
EXPECTED_REWARDS = {
    "track_lin_vel_xy_exp": 1.0,
    "track_ang_vel_z_exp": 0.5,
    "lin_vel_z_l2": -2.0,
    "ang_vel_xy_l2": -0.05,
    "flat_orientation_l2": -0.2,
    "action_rate_l2": -0.01,
}
EXPECTED_PAPER_REWARDS = {
    **EXPECTED_REWARDS,
    "dof_acc_l2": -2.5e-7,
    "joint_power": -2.0e-5,
    "base_height_l2": -1.0,
    "dreamwaq_foot_clearance": -0.01,
    "action_smoothness": -0.01,
    "power_distribution": -1.0e-5,
}


class DreamWaQMinimalFromScratchCfgTest(unittest.TestCase):
    def test_reward_whitelist_contains_only_six_terms(self) -> None:
        cfg = GogoA1PaceDreamWaQMinimalEnvCfg()

        active_rewards = {
            name: term.weight
            for name, term in vars(cfg.rewards).items()
            if term is not None and term.weight != 0.0
        }
        self.assertEqual(active_rewards, EXPECTED_REWARDS)

    def test_command_distribution_remains_omnidirectional(self) -> None:
        cfg = GogoA1PaceDreamWaQMinimalEnvCfg()

        self.assertEqual(
            cfg.commands.base_velocity.category_probabilities,
            (0.20, 0.20, 0.125, 0.15, 0.125, 0.20),
        )
        self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_x, (-0.20, 0.35))
        self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_y, (-0.12, 0.12))
        self.assertEqual(cfg.commands.base_velocity.ranges.ang_vel_z, (-0.30, 0.30))
        self.assertEqual(cfg.commands.base_velocity.resampling_time_range, (4.0, 7.0))

    def test_task_is_flat_phase_free_and_uses_pace_motor(self) -> None:
        cfg = GogoA1PaceDreamWaQMinimalEnvCfg()

        self.assertEqual(cfg.scene.terrain.terrain_type, "plane")
        self.assertIsNone(cfg.scene.terrain.terrain_generator)
        self.assertFalse(hasattr(cfg.observations.policy, "gait_phase"))
        self.assertEqual(set(cfg.scene.robot.actuators), {"base_legs"})
        self.assertEqual(cfg.scene.robot.actuators["base_legs"].class_type.__name__, "PaceDCMotor")

    def test_runner_uses_online_rms_and_detaches_cenet(self) -> None:
        runner = GogoA1PaceDreamWaQMinimalPPORunnerCfg()

        self.assertTrue(runner.policy.actor_obs_normalization)
        self.assertTrue(runner.policy.critic_obs_normalization)
        self.assertTrue(runner.policy.velocity_target_normalization)
        self.assertTrue(runner.policy.detach_cenet_for_actor)
        self.assertEqual(runner.experiment_name, "gogo_a1_pace_dreamwaq_minimal_from_scratch_v0")

    def test_train_and_nominal_play_tasks_are_registered(self) -> None:
        train_spec = gym.spec(TRAIN_TASK)
        play_spec = gym.spec(PLAY_TASK)

        self.assertTrue(train_spec.kwargs["env_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQMinimalEnvCfg"))
        self.assertTrue(play_spec.kwargs["env_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQMinimalPlayEnvCfg"))
        self.assertTrue(
            train_spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQMinimalPPORunnerCfg")
        )

    def test_play_environment_is_nominal(self) -> None:
        cfg = GogoA1PaceDreamWaQMinimalPlayEnvCfg()

        self.assertFalse(cfg.observations.policy.enable_corruption)
        self.assertFalse(cfg.observations.critic.enable_corruption)
        self.assertEqual(cfg.events.add_base_mass.params["mass_distribution_params"], (0.0, 0.0))
        self.assertEqual(cfg.events.physics_material.params["static_friction_range"], (1.0, 1.0))
        self.assertEqual(cfg.events.physics_material.params["dynamic_friction_range"], (1.0, 1.0))

    def test_dedicated_launcher_cannot_resume(self) -> None:
        source = (REPO_ROOT / "start_dreamwaq_minimal_training.cmd").read_text(encoding="utf-8")

        self.assertIn(TRAIN_TASK, source)
        for forbidden in ("--resume", "--checkpoint", "GOGO_RESUME_PATH", "model_498.pt"):
            self.assertNotIn(forbidden, source)

    def test_fresh_runtime_start_clears_inherited_resume_path(self) -> None:
        source = (REPO_ROOT / "gogo-learn/runtime_control.ps1").read_text(encoding="utf-8")

        clear_resume = "Remove-Item Env:GOGO_RESUME_PATH -ErrorAction SilentlyContinue"
        self.assertIn(clear_resume, source)
        self.assertLess(source.index(clear_resume), source.index("$arguments = @($TrainScript"))

    def test_full_speed_changes_only_command_ranges(self) -> None:
        baseline = GogoA1PaceDreamWaQMinimalEnvCfg()
        full_speed = GogoA1PaceDreamWaQMinimalFullSpeedEnvCfg()

        self.assertEqual(full_speed.commands.base_velocity.ranges.lin_vel_x, (-0.30, 0.65))
        self.assertEqual(full_speed.commands.base_velocity.ranges.lin_vel_y, (-0.25, 0.25))
        self.assertEqual(full_speed.commands.base_velocity.ranges.ang_vel_z, (-0.60, 0.60))
        self.assertEqual(
            full_speed.commands.base_velocity.category_probabilities,
            baseline.commands.base_velocity.category_probabilities,
        )
        baseline_rewards = {
            name: term.weight
            for name, term in vars(baseline.rewards).items()
            if term is not None and term.weight != 0.0
        }
        full_speed_rewards = {
            name: term.weight
            for name, term in vars(full_speed.rewards).items()
            if term is not None and term.weight != 0.0
        }
        self.assertEqual(full_speed_rewards, baseline_rewards)
        self.assertEqual(full_speed_rewards, EXPECTED_REWARDS)

    def test_full_speed_runner_and_tasks_are_isolated(self) -> None:
        runner = GogoA1PaceDreamWaQMinimalFullSpeedPPORunnerCfg()
        baseline_runner = GogoA1PaceDreamWaQMinimalPPORunnerCfg()
        train_spec = gym.spec(FULL_SPEED_TASK)
        play_spec = gym.spec(FULL_SPEED_PLAY_TASK)

        self.assertEqual(runner.experiment_name, "gogo_a1_pace_dreamwaq_minimal_full_speed_v0")
        self.assertTrue(runner.policy.detach_cenet_for_actor)
        self.assertEqual(runner.policy.to_dict(), baseline_runner.policy.to_dict())
        self.assertEqual(runner.algorithm.to_dict(), baseline_runner.algorithm.to_dict())
        self.assertTrue(train_spec.kwargs["env_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQMinimalFullSpeedEnvCfg"))
        self.assertTrue(
            play_spec.kwargs["env_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQMinimalFullSpeedPlayEnvCfg")
        )
        self.assertTrue(
            train_spec.kwargs["rsl_rl_cfg_entry_point"].endswith(
                ":GogoA1PaceDreamWaQMinimalFullSpeedPPORunnerCfg"
            )
        )

    def test_full_speed_play_is_nominal(self) -> None:
        cfg = GogoA1PaceDreamWaQMinimalFullSpeedPlayEnvCfg()

        self.assertFalse(cfg.observations.policy.enable_corruption)
        self.assertFalse(cfg.observations.critic.enable_corruption)
        self.assertEqual(cfg.events.add_base_mass.params["mass_distribution_params"], (0.0, 0.0))

    def test_joint_power_ab_adds_only_paper_joint_power_reward(self) -> None:
        control = GogoA1PaceDreamWaQMinimalFullSpeedEnvCfg()
        treatment = GogoA1PaceDreamWaQMinimalFullSpeedJointPowerEnvCfg()

        self.assertEqual(
            treatment.commands.base_velocity.ranges.to_dict(),
            control.commands.base_velocity.ranges.to_dict(),
        )
        control_rewards = {
            name: term.weight
            for name, term in vars(control.rewards).items()
            if term is not None and term.weight != 0.0
        }
        treatment_rewards = {
            name: term.weight
            for name, term in vars(treatment.rewards).items()
            if term is not None and term.weight != 0.0
        }
        self.assertEqual(set(treatment_rewards) - set(control_rewards), {"joint_power"})
        self.assertEqual(treatment_rewards["joint_power"], -2.0e-5)
        self.assertEqual(
            {name: weight for name, weight in treatment_rewards.items() if name != "joint_power"},
            control_rewards,
        )
        self.assertIs(treatment.rewards.joint_power.func, gogo_mdp.joint_power_l1)

    def test_joint_power_ab_runner_and_tasks_are_isolated(self) -> None:
        control = GogoA1PaceDreamWaQMinimalFullSpeedPPORunnerCfg()
        treatment = GogoA1PaceDreamWaQMinimalFullSpeedJointPowerPPORunnerCfg()
        train_spec = gym.spec(JOINT_POWER_TASK)
        play_spec = gym.spec(JOINT_POWER_PLAY_TASK)

        self.assertEqual(treatment.experiment_name, "gogo_a1_pace_dreamwaq_minimal_full_speed_joint_power_v0")
        self.assertEqual(treatment.policy.to_dict(), control.policy.to_dict())
        self.assertEqual(treatment.algorithm.to_dict(), control.algorithm.to_dict())
        self.assertTrue(
            train_spec.kwargs["env_cfg_entry_point"].endswith(
                ":GogoA1PaceDreamWaQMinimalFullSpeedJointPowerEnvCfg"
            )
        )
        self.assertTrue(
            play_spec.kwargs["env_cfg_entry_point"].endswith(
                ":GogoA1PaceDreamWaQMinimalFullSpeedJointPowerPlayEnvCfg"
            )
        )
        self.assertTrue(
            train_spec.kwargs["rsl_rl_cfg_entry_point"].endswith(
                ":GogoA1PaceDreamWaQMinimalFullSpeedJointPowerPPORunnerCfg"
            )
        )

    def test_paper_rewards_full_speed_uses_exact_twelve_term_contract(self) -> None:
        cfg = GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg()

        active_rewards = {
            name: term.weight
            for name, term in vars(cfg.rewards).items()
            if term is not None and term.weight != 0.0
        }
        self.assertEqual(active_rewards, EXPECTED_PAPER_REWARDS)
        self.assertEqual(cfg.rewards.track_lin_vel_xy_exp.params["std"], 0.5)
        self.assertEqual(cfg.rewards.track_ang_vel_z_exp.params["std"], 0.5)
        self.assertEqual(cfg.rewards.base_height_l2.params["target_height"], 0.36)
        self.assertEqual(cfg.rewards.dreamwaq_foot_clearance.params["desired_clearance"], 0.08)
        self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_x, (-0.30, 0.65))
        self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_y, (-0.25, 0.25))
        self.assertEqual(cfg.commands.base_velocity.ranges.ang_vel_z, (-0.60, 0.60))
        self.assertIsNone(getattr(cfg.rewards, "pace_foot_slide", None))
        self.assertIsNone(getattr(cfg.rewards, "feet_air_time", None))

    def test_paper_rewards_runner_tasks_and_fresh_launcher_are_isolated(self) -> None:
        runner = GogoA1PaceDreamWaQPaperRewardsFullSpeedPPORunnerCfg()
        baseline = GogoA1PaceDreamWaQMinimalFullSpeedPPORunnerCfg()
        train_spec = gym.spec(PAPER_REWARDS_TASK)
        play_spec = gym.spec(PAPER_REWARDS_PLAY_TASK)
        launcher = (REPO_ROOT / "start_dreamwaq_paper_rewards_training.cmd").read_text(encoding="utf-8")

        self.assertEqual(runner.experiment_name, "gogo_a1_pace_dreamwaq_paper_rewards_full_speed_v0")
        self.assertEqual(runner.max_iterations, 1000)
        self.assertEqual(runner.policy.to_dict(), baseline.policy.to_dict())
        self.assertEqual(runner.algorithm.to_dict(), baseline.algorithm.to_dict())
        self.assertTrue(
            train_spec.kwargs["env_cfg_entry_point"].endswith(
                ":GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg"
            )
        )
        self.assertTrue(
            play_spec.kwargs["env_cfg_entry_point"].endswith(
                ":GogoA1PaceDreamWaQPaperRewardsFullSpeedPlayEnvCfg"
            )
        )
        self.assertIn(PAPER_REWARDS_TASK, launcher)
        for forbidden in ("--resume", "--checkpoint", "GOGO_RESUME_PATH", "model_"):
            self.assertNotIn(forbidden, launcher)


if __name__ == "__main__":
    unittest.main()
