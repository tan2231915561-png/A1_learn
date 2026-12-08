from __future__ import annotations

import ast
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_function(path, name, scope):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if not functions:
        raise AssertionError(f"Missing function: {name}")
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def standard_air_time():
    path = Path(r"D:\NVIDIA\IsaacLab\source\isaaclab_tasks\isaaclab_tasks\manager_based\locomotion\velocity\mdp\rewards.py")
    return load_function(path, "feet_air_time", {
        "torch": torch, "ManagerBasedRLEnv": object, "SceneEntityCfg": object,
    })


class OptionalFeetAirTimeTest(unittest.TestCase):
    def configure(self, cfg):
        def sensor(name, **kwargs):
            return SimpleNamespace(name=name, **kwargs)

        fn = load_function(ROOT / "isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py",
                           "_apply_optional_feet_air_time", {
                               "os": os, "math": math, "RewTerm": SimpleNamespace,
                               "SceneEntityCfg": sensor,
                               "velocity_mdp": SimpleNamespace(feet_air_time=standard_air_time()),
                           })
        fn(cfg)

    def cfg(self):
        return SimpleNamespace(
            rewards=SimpleNamespace(feet_air_time=None, dreamwaq_foot_clearance=SimpleNamespace(weight=-0.75)),
            scene=SimpleNamespace(contact_forces=SimpleNamespace(track_air_time=False)),
        )

    def test_unset_option_preserves_existing_reward_and_sensor(self):
        cfg = self.cfg()
        with patch.dict(os.environ, {}, clear=True):
            self.configure(cfg)
        self.assertIsNone(cfg.rewards.feet_air_time)
        self.assertFalse(cfg.scene.contact_forces.track_air_time)

    def test_enabled_option_tracks_all_four_feet_without_replacing_clearance(self):
        cfg = self.cfg()
        with patch.dict(os.environ, {"GOGO_FEET_AIR_TIME_WEIGHT": "1.0"}, clear=True):
            self.configure(cfg)
        term = cfg.rewards.feet_air_time
        self.assertEqual(term.weight, 1.0)
        self.assertEqual(term.params["threshold"], 0.5)
        self.assertEqual(term.params["command_name"], "base_velocity")
        self.assertEqual(term.params["sensor_cfg"].name, "contact_forces")
        self.assertEqual(term.params["sensor_cfg"].body_names, ["FL_foot", "FR_foot", "RL_foot", "RR_foot"])
        self.assertTrue(cfg.scene.contact_forces.track_air_time)
        self.assertEqual(cfg.rewards.dreamwaq_foot_clearance.weight, -0.75)

    def test_weight_and_threshold_can_be_configured(self):
        cfg = self.cfg()
        with patch.dict(os.environ, {"GOGO_FEET_AIR_TIME_WEIGHT": "0.3", "GOGO_FEET_AIR_TIME_THRESHOLD": "0.2"}, clear=True):
            self.configure(cfg)
        self.assertEqual(cfg.rewards.feet_air_time.weight, 0.3)
        self.assertEqual(cfg.rewards.feet_air_time.params["threshold"], 0.2)

    def test_invalid_values_fail_before_modifying_configuration(self):
        for key in ("GOGO_FEET_AIR_TIME_WEIGHT", "GOGO_FEET_AIR_TIME_THRESHOLD"):
            for value in ("nan", "inf", "-0.1"):
                with self.subTest(key=key, value=value):
                    cfg = self.cfg()
                    options = {"GOGO_FEET_AIR_TIME_WEIGHT": "1.0", key: value}
                    with patch.dict(os.environ, options, clear=True):
                        with self.assertRaises(ValueError):
                            self.configure(cfg)
                    self.assertIsNone(cfg.rewards.feet_air_time)


class StandardFeetAirTimeBehaviorTest(unittest.TestCase):
    def reward(self, times, contacts, commands):
        sensor = SimpleNamespace(
            data=SimpleNamespace(last_air_time=torch.tensor(times, dtype=torch.float32)),
            compute_first_contact=lambda dt: torch.tensor(contacts, dtype=torch.bool),
        )
        env = SimpleNamespace(
            step_dt=0.02, scene=SimpleNamespace(sensors={"contact_forces": sensor}),
            command_manager=SimpleNamespace(get_command=lambda name: torch.tensor(commands, dtype=torch.float32)),
        )
        cfg = SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
        return standard_air_time()(env, "base_velocity", cfg, 0.5)

    def test_only_landing_feet_contribute(self):
        result = self.reward([[0.8, 0.1, 0.7, 0.4]], [[True, False, False, True]], [[0.4, 0.0, 0.0]])
        self.assertAlmostEqual(result.item(), 0.2, places=6)

    def test_short_flights_are_negative_and_long_flights_positive(self):
        result = self.reward([[0.2, 0, 0, 0], [0.7, 0, 0, 0]],
                             [[True, False, False, False]] * 2, [[0.4, 0.0, 0.0]] * 2)
        self.assertTrue(torch.allclose(result, torch.tensor([-0.3, 0.2])))

    def test_zero_or_yaw_only_linear_command_disables_airtime_reward(self):
        result = self.reward([[0.8] * 4] * 3, [[True] * 4] * 3,
                             [[0.0, 0.0, 0.0], [0.0, 0.0, 0.8], [0.05, 0.0, 0.0]])
        self.assertTrue(torch.equal(result, torch.zeros(3)))


if __name__ == "__main__":
    unittest.main()
