from __future__ import annotations

from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


class AmpEnvironmentLifecycleTest(unittest.TestCase):
    def test_amp_task_uses_a_dedicated_environment_entry_point(self) -> None:
        registration = (REPO_ROOT / "isaaclab_ext/a1_locomotion/__init__.py").read_text(encoding="utf-8")

        self.assertIn('id="Gogo-A1-PACE-DreamWaQ-AMP-v0"', registration)
        self.assertIn('entry_point=f"{__name__}.envs:DreamWaQAMPEnv"', registration)

    def test_amp_environment_exposes_reference_state_and_terminal_fields(self) -> None:
        source = (REPO_ROOT / "isaaclab_ext/a1_locomotion/envs.py").read_text(encoding="utf-8")

        self.assertIn("class DreamWaQAMPEnv", source)
        self.assertIn("def get_amp_observations", source)
        self.assertIn("pack_amp_state", source)
        self.assertIn('"amp_terminal_state"', source)
        self.assertIn('"amp_terminal_mask"', source)
        self.assertNotIn("amp_foot_pos_body", source)

    def test_amp_environment_terminal_buffer_has_reference_width(self) -> None:
        source = (REPO_ROOT / "isaaclab_ext/a1_locomotion/envs.py").read_text(encoding="utf-8")

        self.assertIn("AMP_STATE_DIM = 31", source)
        self.assertIn("torch.zeros(self.num_envs, self.AMP_STATE_DIM", source)


if __name__ == "__main__":
    unittest.main()
