from __future__ import annotations

from pathlib import Path
import unittest


class AmpRuntimeSmokeContractTest(unittest.TestCase):
    def test_fault_injection_script_checks_pre_reset_terminal_state(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "training/smoke_dreamwaq_amp_system.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("write_root_state_to_sim", source)
        self.assertIn("amp_terminal_state", source)
        self.assertIn("amp_terminal_mask", source)
        self.assertIn("base_contact", source)
        self.assertIn("amp_state_observation_diff_max", source)

    def test_fault_injection_script_reports_finite_values(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "training/smoke_dreamwaq_amp_system.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("torch.isfinite", source)
        self.assertIn('"nonfinite_count"', source)


if __name__ == "__main__":
    unittest.main()
