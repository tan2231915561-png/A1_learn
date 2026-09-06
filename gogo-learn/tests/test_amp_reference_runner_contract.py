from __future__ import annotations

from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


class AmpReferenceRunnerContractTest(unittest.TestCase):
    def test_runner_uses_dreamwaq_runner_persistence(self) -> None:
        source = (REPO_ROOT / "gogo_learn/dreamwaq/amp_rsl_rl.py").read_text(encoding="utf-8")
        base_source = (REPO_ROOT / "gogo_learn/dreamwaq/runner.py").read_text(encoding="utf-8")

        self.assertIn("class DreamWaQAMPOnPolicyRunner(DreamWaQOnPolicyRunner)", source)
        self.assertIn('"cenet_optimizer_state_dict"', base_source)
        self.assertIn('"terrain_curriculum_state"', base_source)
        self.assertIn('"amp_discriminator_state_dict"', source)

    def test_amp_transition_uses_terminal_state_from_environment_extras(self) -> None:
        source = (REPO_ROOT / "gogo_learn/dreamwaq/amp_rsl_rl.py").read_text(encoding="utf-8")

        self.assertIn("amp_terminal_state", source)
        self.assertIn("replace_terminal_next_state", source)
        self.assertIn("amp_terminal_mask", source)
        self.assertNotIn("valid_gate", source)

    def test_discriminator_parameters_share_rl_optimizer_and_cenet_is_separate(self) -> None:
        source = (REPO_ROOT / "gogo_learn/dreamwaq/amp_rsl_rl.py").read_text(encoding="utf-8")
        base_source = (REPO_ROOT / "gogo_learn/dreamwaq/rsl_rl.py").read_text(encoding="utf-8")

        self.assertIn("self._rl_parameters.extend(self.amp_discriminator.parameters())", source)
        self.assertIn("self.cenet_optimizer", base_source)
        self.assertNotIn("self.amp_optimizer =", source)


if __name__ == "__main__":
    unittest.main()
