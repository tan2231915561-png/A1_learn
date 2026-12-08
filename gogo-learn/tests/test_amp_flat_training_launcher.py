from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")


@unittest.skipIf(POWERSHELL is None, "PowerShell is unavailable")
class AmpFlatTrainingLauncherTest(unittest.TestCase):
    def test_privileged_launcher_preserves_clearance_and_training_mix(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model_20097.pt"
            checkpoint.touch()
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-File", str(REPO_ROOT / "training/start_amp_privileged_continuation.ps1"),
                 "-Checkpoint", str(checkpoint), "-Stage", "sampled", "-DryRun"],
                check=True, capture_output=True, text=True,
            )
        settings = json.loads(result.stdout)
        self.assertEqual(settings["RewardProfile"], "flat_go2_calibrated")
        self.assertEqual(settings["Task"], "Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-Sampled-v0")
        self.assertAlmostEqual(settings["TaskWeight"], 0.9)
        self.assertAlmostEqual(settings["AmpWeight"], 0.1)
        self.assertIs(settings["LoadOptimizer"], False)
        self.assertEqual(settings["AMPState"], "restore; replay refills")

    def _settings(self, *extra_args):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model_19598.pt"
            checkpoint.touch()
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-File", str(REPO_ROOT / "training/start_amp_flat_calibrated_short_run.ps1"),
                 "-Checkpoint", str(checkpoint), "-Iterations", "500", "-RewardMode", "lerp",
                 "-TaskWeight", "0.2", "-AmpRewardCoefficient", "0.5", "-DryRun", *extra_args],
                check=True, capture_output=True, text=True,
            )
        return json.loads(result.stdout)

    def test_default_preserves_ppo_cenet_optimizer(self):
        settings = self._settings()
        self.assertEqual(settings["PPOCENetOptimizer"], "preserve")
        self.assertIs(settings.get("LoadOptimizer"), True)

    def test_reset_optimizers_is_explicit_and_keeps_requested_reward_mix(self):
        settings = self._settings("-ResetOptimizers")
        self.assertEqual(settings["PPOCENetOptimizer"], "reset")
        self.assertIs(settings.get("LoadOptimizer"), False)
        self.assertEqual(settings["AMPState"], "rebuild")
        self.assertEqual(settings["Iterations"], 500)
        self.assertEqual(settings["Envs"], 1024)
        self.assertAlmostEqual(settings["TaskWeight"], 0.2)
        self.assertAlmostEqual(settings["AmpWeight"], 0.8)
        self.assertAlmostEqual(settings["AmpRewardCoefficient"], 0.5)


if __name__ == "__main__":
    unittest.main()
