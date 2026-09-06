from __future__ import annotations

from pathlib import Path
import unittest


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


if __name__ == "__main__":
    unittest.main()
