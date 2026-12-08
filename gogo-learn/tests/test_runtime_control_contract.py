from __future__ import annotations

import os
import io
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class RuntimeControlContractTest(unittest.TestCase):
    def test_marker_wait_checks_log_before_short_process_exit(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "runtime_control.ps1").read_text(encoding="utf-8")
        marker_block = source.split("function Wait-ForMarker", 1)[1].split("function Wait-ForHeartbeatAdvance", 1)[0]
        self.assertLess(marker_block.index("Select-String"), marker_block.index("$Process.HasExited"))

    def test_runtime_prepends_reference_rsl_rl_runtime(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "runtime_control.ps1").read_text(encoding="utf-8")
        self.assertIn("runtime\\rsl_rl_3_0_1", source)
        self.assertIn("$env:PYTHONPATH = \"$runtime;", source)

    def test_training_entrypoint_has_an_explicit_rsl_runtime_guard(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "training/isaaclab_train.py").read_text(encoding="utf-8")
        self.assertIn("def _verify_reference_rsl_runtime", source)
        self.assertIn('version != "3.0.1"', source)
        self.assertIn("_verify_reference_rsl_runtime()", source)

    def test_amp_runtime_does_not_silently_swallow_missing_rsl_classes(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "isaaclab_ext/a1_locomotion/__init__.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("GOGO_REQUIRE_DREAMWAQ_RSL", source)
        self.assertIn("raise", source.split("except ModuleNotFoundError", 1)[1].split("return", 1)[0])

    def test_amp_diagnostic_overrides_are_declared(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "runtime_control.ps1").read_text(encoding="utf-8")
        train_source = (Path(__file__).resolve().parents[1] / "training/isaaclab_train.py").read_text(encoding="utf-8")
        for name in (
            "GOGO_AMP_REWARD_COEF",
            "GOGO_AMP_NORMALIZER_RESET",
            "GOGO_TERRAIN_DIFFICULTY_MIN",
            "GOGO_TERRAIN_DIFFICULTY_MAX",
        ):
            self.assertIn(name, source + train_source)

    def test_amp_reward_override_rejects_invalid_values(self) -> None:
        from training.isaaclab_train import _gogo_apply_amp_diagnostic_overrides

        cfg = SimpleNamespace(algorithm=SimpleNamespace(amp_reward_coef=0.5))
        os.environ["GOGO_AMP_REWARD_COEF"] = "1.25"
        try:
            _gogo_apply_amp_diagnostic_overrides(cfg)
            self.assertEqual(cfg.algorithm.amp_reward_coef, 1.25)
            os.environ["GOGO_AMP_REWARD_COEF"] = "nan"
            with self.assertRaises(ValueError):
                _gogo_apply_amp_diagnostic_overrides(cfg)
        finally:
            os.environ.pop("GOGO_AMP_REWARD_COEF", None)

    def test_amp_reward_mode_override_supports_additive(self) -> None:
        from training.isaaclab_train import _gogo_apply_amp_diagnostic_overrides

        cfg = SimpleNamespace(algorithm=SimpleNamespace(amp_reward_coef=0.5, amp_reward_mode="lerp"))
        os.environ["GOGO_AMP_REWARD_MODE"] = "additive"
        try:
            _gogo_apply_amp_diagnostic_overrides(cfg)
            self.assertEqual(cfg.algorithm.amp_reward_mode, "additive")
        finally:
            os.environ.pop("GOGO_AMP_REWARD_MODE", None)

    def test_additive_override_does_not_report_an_active_lerp_mix(self) -> None:
        from training.isaaclab_train import _gogo_apply_amp_diagnostic_overrides

        cfg = SimpleNamespace(algorithm=SimpleNamespace(amp_reward_mode="additive", amp_task_reward_lerp=0.5))
        output = io.StringIO()
        with patch.dict(os.environ, {"GOGO_AMP_TASK_REWARD_LERP": "0.9"}, clear=True), redirect_stdout(output):
            _gogo_apply_amp_diagnostic_overrides(cfg)
        self.assertEqual(cfg.algorithm.amp_task_reward_lerp, 0.9)
        self.assertNotIn("AMP reward mix override", output.getvalue())
        self.assertIn("inactive in additive mode", output.getvalue())

    def test_velocity_range_overrides_bound_actual_categorical_samples(self) -> None:
        import torch
        from isaaclab_ext.a1_locomotion.velocity_command_sampling import sample_velocity_categories
        from training.isaaclab_train import _gogo_apply_terrain_and_command_overrides

        command = SimpleNamespace(
            ranges=SimpleNamespace(lin_vel_x=(-1.0, 2.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.5, 1.5)),
            min_abs_x=0.10, min_abs_y=0.08, min_abs_yaw=0.12,
        )
        cfg = SimpleNamespace(commands=SimpleNamespace(base_velocity=command))
        with patch.dict(os.environ, {
            "GOGO_COMMAND_RANGE_X": "-0.6,0.8",
            "GOGO_COMMAND_RANGE_Y": "-0.3,0.3",
            "GOGO_COMMAND_RANGE_YAW": "-1.1,1.1",
        }, clear=True):
            _gogo_apply_terrain_and_command_overrides(cfg)
        self.assertEqual(command.ranges.lin_vel_x, (-0.6, 0.8))
        self.assertEqual(command.ranges.lin_vel_y, (-0.3, 0.3))
        self.assertEqual(command.ranges.ang_vel_z, (-1.1, 1.1))
        sampled, _ = sample_velocity_categories(
            20000, device="cpu", lin_vel_x=command.ranges.lin_vel_x,
            lin_vel_y=command.ranges.lin_vel_y, ang_vel_z=command.ranges.ang_vel_z,
            min_abs_x=command.min_abs_x, min_abs_y=command.min_abs_y, min_abs_yaw=command.min_abs_yaw,
        )
        self.assertTrue(torch.all(sampled >= torch.tensor([-0.6, -0.3, -1.1])))
        self.assertTrue(torch.all(sampled <= torch.tensor([0.8, 0.3, 1.1])))

    def test_velocity_range_override_rejects_invalid_or_unsampleable_ranges(self) -> None:
        from training.isaaclab_train import _gogo_apply_terrain_and_command_overrides

        for value in ("nan,0.8", "0.8,-0.6", "0.1,0.8", "-0.01,0.01", "-0.6,0.8,1.0"):
            with self.subTest(value=value):
                command = SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(-1.0, 2.0)), min_abs_x=0.10)
                cfg = SimpleNamespace(commands=SimpleNamespace(base_velocity=command))
                with patch.dict(os.environ, {"GOGO_COMMAND_RANGE_X": value}, clear=True):
                    with self.assertRaises(ValueError):
                        _gogo_apply_terrain_and_command_overrides(cfg)

    def test_terrain_and_fixed_command_overrides_are_applied_together(self) -> None:
        from training.isaaclab_train import _gogo_apply_terrain_and_command_overrides

        cfg = SimpleNamespace(
            curriculum=SimpleNamespace(),
            scene=SimpleNamespace(
                terrain=SimpleNamespace(terrain_generator=SimpleNamespace(difficulty_range=(0.0, 1.0)))
            ),
            commands=SimpleNamespace(
                base_velocity=SimpleNamespace(
                    ranges=SimpleNamespace(lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)),
                    resampling_time_range=(1.0, 2.0),
                    rel_standing_envs=0.2,
                    heading_command=True,
                    rel_heading_envs=1.0,
                )
            ),
        )
        os.environ.update(
            {
                "GOGO_TERRAIN_DIFFICULTY_MIN": "0.2",
                "GOGO_TERRAIN_DIFFICULTY_MAX": "0.4",
                "GOGO_FIXED_COMMAND": "0.35,0,0",
            }
        )
        try:
            _gogo_apply_terrain_and_command_overrides(cfg)
            self.assertEqual(cfg.scene.terrain.terrain_generator.difficulty_range, (0.2, 0.4))
            self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_x, (0.35, 0.35))
            self.assertEqual(cfg.commands.base_velocity.ranges.lin_vel_y, (0.0, 0.0))
            self.assertEqual(cfg.commands.base_velocity.ranges.ang_vel_z, (0.0, 0.0))
            self.assertFalse(cfg.commands.base_velocity.heading_command)
            self.assertEqual(cfg.commands.base_velocity.rel_standing_envs, 0.0)
        finally:
            for name in (
                "GOGO_TERRAIN_DIFFICULTY_MIN",
                "GOGO_TERRAIN_DIFFICULTY_MAX",
                "GOGO_FIXED_COMMAND",
            ):
                os.environ.pop(name, None)


if __name__ == "__main__":
    unittest.main()
