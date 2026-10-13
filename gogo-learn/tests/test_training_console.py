from pathlib import Path
import unittest


CONSOLE = Path(__file__).resolve().parents[1] / "training_console.py"


class TrainingConsoleContractTest(unittest.TestCase):
    def test_console_parses_and_charts_reference_loss_and_stability_metrics(self) -> None:
        source = CONSOLE.read_text(encoding="utf-8")

        self.assertIn('"value_function"', source)
        self.assertIn('"surrogate"', source)
        self.assertIn('"cenet_estimation"', source)
        self.assertIn('"cenet_reconstruction"', source)
        self.assertIn('"cenet_kl"', source)
        self.assertIn('"base_contact"', source)
        self.assertIn("self.loss_chart", source)
        self.assertIn("LOSS_CHART_SERIES", source)

    def test_console_starts_the_pure_reference_task(self) -> None:
        source = CONSOLE.read_text(encoding="utf-8")
        launcher = (CONSOLE.parents[1] / "start_dreamwaq_training.cmd").read_text(encoding="utf-8")

        self.assertIn('"start_dreamwaq_training.cmd"', source)
        self.assertNotIn("run_windows_pace_dreamwaq_ab_from_scratch.cmd", source)
        self.assertNotIn('self.mode.get()', source)
        self.assertIn('-Task "Gogo-A1-PACE-DreamWaQ-Reference-v0"', launcher)
        self.assertIn('"%GOGO_NUM_ENVS%"', launcher)
        self.assertIn('"%GOGO_MAX_ITERATIONS%"', launcher)

    def test_runtime_control_has_opt_in_visual_training(self) -> None:
        runtime = (CONSOLE.parents[1] / "gogo-learn" / "runtime_control.ps1").read_text(encoding="utf-8")

        self.assertIn("[switch]$Visualize", runtime)
        self.assertIn("if (-not $Visualize) { $arguments += '--headless' }", runtime)


if __name__ == "__main__":
    unittest.main()
