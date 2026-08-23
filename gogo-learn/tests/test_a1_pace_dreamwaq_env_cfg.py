from __future__ import annotations

import os
from pathlib import Path
import unittest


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
    GogoA1PaceDreamWaQRoughGeoEnvCfg,
)


class PaceDreamWaQEnvironmentCfgTest(unittest.TestCase):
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

    def test_roughgeo_keeps_full_dreamwaq_terrain(self) -> None:
        cfg = GogoA1PaceDreamWaQRoughGeoEnvCfg()

        self.assert_pace_contract(cfg)
        self.assertEqual(cfg.scene.terrain.terrain_type, "generator")
        self.assertIsNotNone(cfg.scene.terrain.terrain_generator)
        self.assertTrue(cfg.scene.terrain.terrain_generator.curriculum)


if __name__ == "__main__":
    unittest.main()
