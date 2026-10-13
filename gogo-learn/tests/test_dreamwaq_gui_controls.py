from __future__ import annotations

import unittest
from pathlib import Path

from gogo_learn.dreamwaq.command_input import HeldVelocityCommandController
from gogo_learn.dreamwaq.terrain_presets import TERRAIN_PRESETS, resolve_terrain_preset


class HeldVelocityCommandControllerTest(unittest.TestCase):
    def make_controller(self) -> HeldVelocityCommandController:
        return HeldVelocityCommandController(
            initial=(0.0, 0.0, 0.0),
            x_step=0.25,
            y_step=0.10,
            yaw_step=0.20,
            min_x=-0.50,
            max_x=0.75,
            max_y=0.30,
            max_yaw=0.60,
        )

    def test_held_key_ramps_and_release_zeroes_that_axis(self) -> None:
        controller = self.make_controller()

        self.assertEqual(controller.update({"W"})[0], 0.25)
        self.assertEqual(controller.update({"W"})[0], 0.50)
        self.assertEqual(controller.update({"W"})[0], 0.75)
        self.assertEqual(controller.update(set()), (0.0, 0.0, 0.0))

    def test_each_axis_is_independent_and_opposing_keys_cancel(self) -> None:
        controller = self.make_controller()

        self.assertEqual(controller.update({"Q"}), (0.0, 0.10, 0.0))
        self.assertEqual(controller.update({"A"}), (0.0, 0.0, 0.20))
        self.assertEqual(controller.update({"W", "S", "A", "D"}), (0.0, 0.0, 0.0))
        self.assertEqual(controller.update({"E"}), (0.0, -0.10, 0.0))

    def test_space_zeroes_all_axes_and_limits_are_respected(self) -> None:
        controller = self.make_controller()

        for _ in range(10):
            command = controller.update({"W", "Q", "A"})
        self.assertEqual(command, (0.75, 0.30, 0.60))
        self.assertEqual(controller.update({"SPACE"}), (0.0, 0.0, 0.0))


class TerrainPresetTest(unittest.TestCase):
    def test_expected_presets_are_available(self) -> None:
        self.assertEqual(
            set(TERRAIN_PRESETS),
            {"mixed", "flat", "stairs", "rough", "boxes", "low", "mid", "high"},
        )

    def test_preset_definitions_are_explicit(self) -> None:
        self.assertTrue(resolve_terrain_preset("flat").flat)
        self.assertEqual(resolve_terrain_preset("stairs").terrain_types, ("pyramid_stairs", "pyramid_stairs_inv"))
        self.assertEqual(resolve_terrain_preset("high").difficulty_range, (0.7, 1.0))
        with self.assertRaises(ValueError):
            resolve_terrain_preset("unknown")


class GuiIntegrationContractTest(unittest.TestCase):
    def test_gui_forwards_model_and_terrain_to_teleop(self) -> None:
        root = Path(__file__).resolve().parents[1]
        gui_source = (root / "model_inference_gui.py").read_text(encoding="utf-8")
        teleop_source = (root / "training" / "isaaclab_dreamwaq_teleop_follow.py").read_text(encoding="utf-8")

        self.assertIn("discover_checkpoints", gui_source)
        self.assertIn("--terrain-preset", gui_source)
        self.assertIn("TERRAIN_PRESET_LABELS[self.terrain_label.get()]", gui_source)
        self.assertIn("PLAY_SCRIPT = PROJECT_ROOT /", gui_source)
        self.assertIn("keyboard.update_from_held()", teleop_source)
        self.assertIn("resolve_terrain_preset(args_cli.terrain_preset)", teleop_source)



if __name__ == "__main__":
    unittest.main()
