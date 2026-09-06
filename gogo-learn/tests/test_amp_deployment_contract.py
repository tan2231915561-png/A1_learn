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
        self.assertIn("GogoA1PaceDreamWaQAMPPlayRunnerCfg", amp_play_block)


if __name__ == "__main__":
    unittest.main()
