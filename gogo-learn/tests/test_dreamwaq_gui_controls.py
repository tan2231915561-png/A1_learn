from __future__ import annotations

import argparse
import ast
import contextlib
import io
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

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

    def test_reference_command_limit_preserves_single_axis_and_scales_combined_keys(self) -> None:
        controller = HeldVelocityCommandController(
            min_x=-0.12, max_x=0.12, max_y=0.048, max_yaw=0.50,
            reference_caps=(0.12, 0.048, 0.50),
        )
        for _ in range(5):
            command = controller.update({"S"})
        self.assertEqual(command, (-0.12, 0.0, 0.0))
        controller.reset()
        for _ in range(5):
            command = controller.update({"W", "D"})
        self.assertEqual(command, (0.06, 0.0, -0.25))
        self.assertEqual(controller.update({"W"}), (0.12, 0.0, 0.0))
        self.assertEqual(controller.update(set()), (0.0, 0.0, 0.0))

    def test_default_keyboard_mode_clears_initial_command_when_keys_are_released(self) -> None:
        controller = HeldVelocityCommandController(initial=(0.25, -0.10, 0.20))

        self.assertEqual(controller.update(set()), (0.0, 0.0, 0.0))

    def test_fixed_mode_preserves_clamped_initial_command_and_ignores_movement_keys(self) -> None:
        controller = HeldVelocityCommandController(initial=(5.0, -5.0, 5.0), control_mode="fixed")

        self.assertEqual(controller.as_tuple(), (0.75, -0.35, 0.80))
        for held in (set(), {"W", "Q", "A"}, {"S", "E", "D"}, set()):
            self.assertEqual(controller.update(held), (0.75, -0.35, 0.80))

    def test_fixed_mode_space_stops_and_movement_keys_cannot_resume(self) -> None:
        controller = HeldVelocityCommandController(initial=(0.25, -0.10, 0.20), control_mode="fixed")

        self.assertEqual(controller.update({"SPACE", "W"}), (0.0, 0.0, 0.0))
        self.assertEqual(controller.update({"W", "Q", "A"}), (0.0, 0.0, 0.0))
        self.assertEqual(controller.update(set()), (0.0, 0.0, 0.0))

    def test_fixed_mode_reset_stays_stopped(self) -> None:
        controller = HeldVelocityCommandController(initial=(0.25, -0.10, 0.20), control_mode="fixed")

        controller.reset()

        self.assertEqual(controller.update(set()), (0.0, 0.0, 0.0))
        self.assertEqual(controller.update({"W"}), (0.0, 0.0, 0.0))

    def test_unknown_control_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "control_mode"):
            HeldVelocityCommandController(control_mode="unknown")


class TeleopCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source_path = Path(__file__).resolve().parents[1] / "training" / "isaaclab_dreamwaq_teleop_follow.py"
        tree = ast.parse(cls.source_path.read_text(encoding="utf-8"))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"build_parser", "parse_cli_args"}]
        # The Isaac Lab extensions add unrelated options; parse our real CLI without starting the app.
        scope = {
            "argparse": argparse,
            "math": math,
            "DEFAULT_TASK": "test-task",
            "cli_args": SimpleNamespace(add_rsl_rl_args=lambda parser: None),
            "AppLauncher": SimpleNamespace(add_app_launcher_args=lambda parser: None),
        }
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(cls.source_path), "exec"), scope)
        cls.helpers = scope

    def parse(self, *arguments: str) -> argparse.Namespace:
        return self.helpers["parse_cli_args"](list(arguments))

    def assert_rejected(self, *arguments: str) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            self.parse(*arguments)
        self.assertEqual(raised.exception.code, 2)

    def test_control_mode_defaults_to_keyboard_and_accepts_fixed_command(self) -> None:
        self.assertEqual(self.parse().control_mode, "keyboard")
        arguments = self.parse("--control-mode", "fixed", "--initial-command-x", "0.5",
                               "--initial-command-y", "-0.2", "--initial-command-yaw", "0.3")
        self.assertEqual(arguments.control_mode, "fixed")
        self.assertEqual((arguments.initial_command_x, arguments.initial_command_y,
                          arguments.initial_command_yaw), (0.5, -0.2, 0.3))
        self.assert_rejected("--control-mode", "unknown")

    def test_non_finite_commands_limits_and_steps_are_rejected(self) -> None:
        for option in ("--initial-command-x", "--initial-command-y", "--initial-command-yaw",
                       "--min-x", "--max-x", "--max-y", "--max-yaw",
                       "--x-step", "--y-step", "--yaw-step"):
            for value in ("nan", "inf", "-inf"):
                with self.subTest(option=option, value=value):
                    self.assert_rejected(f"{option}={value}")

    def test_command_limits_include_zero_and_bound_initial_command(self) -> None:
        for arguments in (("--min-x", "0.1"), ("--max-x", "-0.1"),
                          ("--max-y", "-0.1"), ("--max-yaw", "-0.1"),
                          ("--initial-command-x", "1.0"), ("--initial-command-x", "-0.5"),
                          ("--initial-command-y", "0.4"), ("--initial-command-yaw", "-0.9")):
            with self.subTest(arguments=arguments):
                self.assert_rejected(*arguments)
        self.parse("--min-x", "0", "--max-x", "0", "--max-y", "0", "--max-yaw", "0")

    def test_terrain_difficulty_is_paired_finite_ordered_and_within_unit_interval(self) -> None:
        for arguments in (("--terrain-difficulty-min", "0.2"), ("--terrain-difficulty-max", "0.7"),
                          ("--terrain-difficulty-min", "0.8", "--terrain-difficulty-max", "0.2"),
                          ("--terrain-difficulty-min", "-0.1", "--terrain-difficulty-max", "0.2"),
                          ("--terrain-difficulty-min", "0.2", "--terrain-difficulty-max", "1.1"),
                          ("--terrain-difficulty-min", "nan", "--terrain-difficulty-max", "0.2"),
                          ("--terrain-difficulty-min", "0.2", "--terrain-difficulty-max", "inf")):
            with self.subTest(arguments=arguments):
                self.assert_rejected(*arguments)
        arguments = self.parse("--terrain-preset", "rough", "--terrain-difficulty-min", "0",
                               "--terrain-difficulty-max", "1")
        self.assertEqual((arguments.terrain_difficulty_min, arguments.terrain_difficulty_max), (0.0, 1.0))

    def test_flat_terrain_rejects_ignored_difficulty_options(self) -> None:
        self.parse("--terrain-preset", "flat")
        self.assert_rejected("--terrain-preset", "flat", "--terrain-difficulty-min", "0",
                             "--terrain-difficulty-max", "1")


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
    def make_keyboard(self, control_mode: str, initial: tuple[float, float, float]):
        import torch

        source_path = Path(__file__).resolve().parents[1] / "training" / "isaaclab_dreamwaq_teleop_follow.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        keyboard_class = next(node for node in tree.body
                              if isinstance(node, ast.ClassDef) and node.name == "IncrementalVelocityKeyboard")
        arguments = SimpleNamespace(
            control_mode=control_mode, initial_command_x=initial[0], initial_command_y=initial[1],
            initial_command_yaw=initial[2], x_step=0.05, y_step=0.05, yaw_step=0.1,
            min_x=-0.25, max_x=0.75, max_y=0.35, max_yaw=0.8,
        )
        scope = {
            "torch": torch, "os": SimpleNamespace(name="nt"), "args_cli": arguments,
            "HeldVelocityCommandController": HeldVelocityCommandController,
            "WindowsForegroundKeyPoller": lambda: SimpleNamespace(poll=lambda: [], held_keys=lambda: set()),
        }
        exec(compile(ast.Module(body=[keyboard_class], type_ignores=[]), str(source_path), "exec"), scope)
        with contextlib.redirect_stdout(io.StringIO()):
            return scope["IncrementalVelocityKeyboard"]("cpu")

    def test_fixed_gui_starts_with_clamped_command_and_keeps_it_through_first_tick(self) -> None:
        import torch

        keyboard = self.make_keyboard("fixed", (5.0, -5.0, 5.0))
        expected = torch.tensor((0.75, -0.35, 0.8))
        torch.testing.assert_close(keyboard.command, expected)

        keyboard.update_from_held()

        torch.testing.assert_close(keyboard.command, expected)
        for key in ("SPACE", "R"):
            with self.subTest(key=key):
                keyboard = self.make_keyboard("fixed", (0.5, 0.2, 0.3))
                keyboard._apply_key(key)
                keyboard.update_from_held()
                torch.testing.assert_close(keyboard.command, torch.zeros(3))
                self.assertEqual(keyboard.reset_requested, key == "R")

    def test_keyboard_gui_still_clears_initial_command_on_first_released_tick(self) -> None:
        import torch

        keyboard = self.make_keyboard("keyboard", (0.5, 0.2, 0.3))

        keyboard.update_from_held()

        torch.testing.assert_close(keyboard.command, torch.zeros(3))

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
