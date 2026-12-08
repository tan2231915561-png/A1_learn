from __future__ import annotations

import os
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import torch

PACE_ROOT = Path("D:/NVIDIA/dependencies/a1_pace_dreamwaq_remote_20260813/snapshot/pace-sim2real")
os.environ["A1_PACE_REPOSITORY_ROOT"] = str(PACE_ROOT)
os.environ["A1_PACE_FIT_MANIFEST"] = str(PACE_ROOT / "logs/pace/a1/26_08_13_14-55-03/a1_pace_fit_manifest.posthoc.json")

from tests.pace_test_app import simulation_app  # noqa: E402,F401
from gogo_learn.dreamwaq.amp_reward_config import get_reward_profile  # noqa: E402
from isaaclab_ext.a1_locomotion import mdp  # noqa: E402
from isaaclab_ext.a1_locomotion.go2_motor_zero_offset import randomize_go2_motor_zero_offset  # noqa: E402
from isaaclab_ext.a1_locomotion.go2_zero_offset_trial_env_cfg import (  # noqa: E402
    GogoA1DreamWaQAMPGo2ZeroOffsetEnvCfg,
    GogoA1DreamWaQAMPGo2ZeroOffsetPlayEnvCfg,
)
from isaaclab_ext.a1_locomotion.terrain_recovery_env_cfg import GogoA1PaceDreamWaQAMPTerrainRecoveryEnvCfg  # noqa: E402
from isaaclab_ext.a1_locomotion.pace_actuator_cfg import A1_PACE_JOINT_ORDER  # noqa: E402
from training.isaaclab_train import _gogo_verify_a1_motor_runtime  # noqa: E402


class Go2ZeroOffsetTrialCfgTest(unittest.TestCase):
    def test_trial_final_calibrated_profile_always_selects_l1_height(self):
        with patch.dict(os.environ, {"GOGO_REWARD_PROFILE": "flat_full_task"}):
            cfg = GogoA1DreamWaQAMPGo2ZeroOffsetEnvCfg()
        self.assertEqual(cfg.rewards.base_height_l2.weight, -5.0)
        self.assertIs(cfg.rewards.base_height_l2.func, mdp.finite_base_height_l1)
        self.assertEqual(cfg.rewards.base_height_l2.params["target_height"], 0.314)

    def runtime_env(self, offset=0.0, fitted=0.0):
        motor = type("ReportedPaceDCMotor", (), {})()
        motor.cfg = SimpleNamespace(encoder_bias=fitted)
        motor.encoder_bias = torch.full((4, 12), offset)
        term = SimpleNamespace(_joint_names=list(A1_PACE_JOINT_ORDER))
        unwrapped = SimpleNamespace(
            scene={"robot": SimpleNamespace(actuators={"base_legs": motor})},
            action_manager=SimpleNamespace(get_term=lambda name: term),
            physics_dt=0.002, cfg=SimpleNamespace(sim=SimpleNamespace(dt=0.002), decimation=10),
        )
        return SimpleNamespace(unwrapped=unwrapped)

    def test_runtime_guard_accepts_trial_reporting_motor(self):
        _gogo_verify_a1_motor_runtime(self.runtime_env(offset=0.02),
                                    "Gogo-A1-PACE-DreamWaQ-AMP-Go2-Zero-Offset-v0")
        _gogo_verify_a1_motor_runtime(self.runtime_env(),
                                    "Gogo-A1-PACE-DreamWaQ-AMP-Go2-Zero-Offset-Play-v0")
        for task in ("Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-v0",
                     "Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-Sampled-v0",
                     "Gogo-A1-PACE-DreamWaQ-AMP-Privileged-Play-v0"):
            _gogo_verify_a1_motor_runtime(self.runtime_env(), task)

    def test_runtime_guard_rejects_fitted_or_invalid_trial_bias(self):
        for offset, fitted in ((0.098, 0.0), (0.0, 0.098), (float("nan"), 0.0)):
            with self.subTest(offset=offset, fitted=fitted), self.assertRaises(RuntimeError):
                _gogo_verify_a1_motor_runtime(self.runtime_env(offset, fitted),
                                            "Gogo-A1-PACE-DreamWaQ-AMP-Go2-Zero-Offset-v0")
        with self.assertRaises(RuntimeError):
            _gogo_verify_a1_motor_runtime(self.runtime_env(offset=0.02),
                                        "Gogo-A1-PACE-DreamWaQ-AMP-Go2-Zero-Offset-Play-v0")

    def test_training_trial_keeps_dynamics_and_enables_self_collisions(self):
        with patch.dict(os.environ, {"GOGO_REWARD_PROFILE": "flat_go2_calibrated_no_clearance"}):
            baseline = GogoA1PaceDreamWaQAMPTerrainRecoveryEnvCfg()
            trial = GogoA1DreamWaQAMPGo2ZeroOffsetEnvCfg()
        before = baseline.scene.robot.actuators["base_legs"]
        after = trial.scene.robot.actuators["base_legs"]
        self.assertFalse(baseline.scene.robot.spawn.articulation_props.enabled_self_collisions)
        self.assertTrue(trial.scene.robot.spawn.articulation_props.enabled_self_collisions)
        self.assertEqual(after.encoder_bias, 0.0)
        self.assertNotEqual(before.encoder_bias, 0.0)
        for name in ("class_type", "stiffness", "damping", "max_delay", "effort_limit", "velocity_limit"):
            self.assertEqual(getattr(after, name), getattr(before, name), name)
        event = trial.events.motor_zero_offset
        self.assertEqual(event.mode, "startup")
        self.assertIs(event.func, randomize_go2_motor_zero_offset)
        self.assertEqual(event.params["offset_range"], (-0.035, 0.035))
        for name in get_reward_profile("flat_go2_calibrated_no_clearance"):
            if name != "dreamwaq_foot_clearance":
                self.assertEqual(getattr(trial.rewards, name, None), getattr(baseline.rewards, name, None), name)
        clearance = trial.rewards.dreamwaq_foot_clearance
        self.assertEqual(clearance.weight, -0.5)
        self.assertIs(clearance.func, mdp.dreamwaq_foot_clearance_body_frame)
        self.assertEqual(clearance.params["desired_clearance"], -0.20)
        self.assertIs(trial.curriculum.terrain_levels.func, baseline.curriculum.terrain_levels.func)
        self.assertEqual(trial.amp_expert_state_initialization_prob, 0.85)
        self.assertFalse(trial.observations.critic.enable_corruption)

    def test_play_is_nominal_without_motor_offset_sampling(self):
        cfg = GogoA1DreamWaQAMPGo2ZeroOffsetPlayEnvCfg()
        self.assertTrue(cfg.scene.robot.spawn.articulation_props.enabled_self_collisions)
        self.assertEqual(cfg.scene.robot.actuators["base_legs"].encoder_bias, 0.0)
        self.assertIsNone(cfg.events.motor_zero_offset)
        self.assertFalse(cfg.observations.policy.enable_corruption)
        self.assertFalse(cfg.amp_expert_state_initialization)

    def test_task_entry_points_are_isolated(self):
        for task, config in (
            ("Gogo-A1-PACE-DreamWaQ-AMP-Go2-Zero-Offset-v0", "GogoA1DreamWaQAMPGo2ZeroOffsetEnvCfg"),
            ("Gogo-A1-PACE-DreamWaQ-AMP-Go2-Zero-Offset-Play-v0", "GogoA1DreamWaQAMPGo2ZeroOffsetPlayEnvCfg"),
        ):
            self.assertTrue(gym.spec(task).kwargs["env_cfg_entry_point"].endswith(":" + config))
        self.assertTrue(gym.spec("Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Recovery-v0").kwargs[
            "env_cfg_entry_point"].endswith(":GogoA1PaceDreamWaQAMPTerrainRecoveryEnvCfg"))


if __name__ == "__main__":
    unittest.main()
