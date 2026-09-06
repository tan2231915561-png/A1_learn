from __future__ import annotations

from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


class AmpDeploymentContractTest(unittest.TestCase):
    def test_gui_loads_policy_without_training_optimizer_or_amp_data(self) -> None:
        source = (REPO_ROOT / "training/isaaclab_dreamwaq_teleop_follow.py").read_text(encoding="utf-8")
        self.assertIn("runner.load(str(checkpoint), load_optimizer=False)", source)

    def test_evaluator_loads_policy_without_training_optimizer_or_amp_data(self) -> None:
        source = (REPO_ROOT / "training/evaluate_dreamwaq_locomotion.py").read_text(encoding="utf-8")
        self.assertIn("runner.load(args.checkpoint, load_optimizer=False)", source)

    def test_amp_play_registration_uses_plain_dreamwaq_runner(self) -> None:
        registration = (REPO_ROOT / "isaaclab_ext/a1_locomotion/__init__.py").read_text(encoding="utf-8")
        amp_play_block = registration.split('id="Gogo-A1-PACE-DreamWaQ-AMP-Play-v0"', 1)[1].split("gym.register(", 1)[0]
        self.assertIn("GogoA1PaceDreamWaQAMPContinuationPlayRunnerCfg", amp_play_block)

    def test_gui_auto_selects_amp_play_for_amp_checkpoint_paths(self) -> None:
        source = (REPO_ROOT / "training/isaaclab_dreamwaq_teleop_follow.py").read_text(encoding="utf-8")
        self.assertIn("gogo_a1_pace_dreamwaq_amp_continuation_v0", source)
        self.assertIn("gogo_a1_pace_dreamwaq_amp_v0", source)
        self.assertIn("Gogo-A1-PACE-DreamWaQ-AMP-Play-v0", source)
        self.assertIn("Gogo-A1-PACE-DreamWaQ-AMP-Reference-Play-v0", source)

    def test_runtime_latest_resolves_amp_experiment_for_amp_tasks(self) -> None:
        source = (REPO_ROOT / "runtime_control.ps1").read_text(encoding="utf-8")
        self.assertIn("$AmpExperimentRoot", source)
        self.assertIn("Resolve-LatestAmpCheckpoint", source)
        self.assertIn("if ($Task -match 'AMP')", source)

    def test_explicit_checkpoint_is_not_overridden_by_task_default(self) -> None:
        source = (REPO_ROOT / "runtime_control.ps1").read_text(encoding="utf-8")
        resolver = source.split("function Resolve-RequestedCheckpoint", 1)[1].split("function Get-ProcessTree", 1)[0]
        self.assertGreater(resolver.rfind("return [IO.Path]::GetFullPath($Requested)"), resolver.rfind("if ($Task -match 'AMP')"))

    def test_amp_gui_launcher_is_repository_relative(self) -> None:
        source = (REPO_ROOT.parent / "run_latest_dreamwaq_amp_gui.cmd").read_text(encoding="utf-8")
        self.assertIn("Gogo-A1-PACE-DreamWaQ-AMP-Play-v0", source)
        self.assertIn("latest-amp", source)
        self.assertNotIn("C:\\Users\\", source)


if __name__ == "__main__":
    unittest.main()
