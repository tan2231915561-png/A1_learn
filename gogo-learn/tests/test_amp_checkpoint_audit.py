from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from training.audit_amp_checkpoint import audit_checkpoint


class AmpCheckpointAuditTest(unittest.TestCase):
    @staticmethod
    def _payload() -> dict:
        return {
            "model_state_dict": {"p": torch.ones(2)},
            "optimizer_state_dict": {
                "param_groups": [
                    {"name": "actor_critic", "params": [0]},
                    {"name": "amp_trunk", "params": [1]},
                    {"name": "amp_head", "params": [2]},
                ],
                "state": {},
            },
            "cenet_optimizer_state_dict": {"param_groups": [{}], "state": {}},
            "terrain_curriculum_state": {
                "terrain_levels": torch.zeros(2, dtype=torch.long),
                "terrain_types": torch.zeros(2, dtype=torch.long),
            },
            "amp_discriminator_state_dict": {"net.0.weight": torch.ones(4, 62)},
            "amp_normalizer_state_dict": {"mean": torch.zeros(31), "std": torch.ones(31)},
            "amp_state_dim": 31,
            "amp_manifest_sha256": "a" * 64,
            "iter": 3,
        }

    def test_valid_amp_checkpoint_passes_and_reports_optimizer_groups(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(self._payload(), path)

            report = audit_checkpoint(path, expected_manifest_sha256="a" * 64)

        self.assertTrue(report["valid"])
        self.assertEqual(report["iteration"], 3)
        self.assertEqual(report["optimizer_group_names"], ["actor_critic", "amp_trunk", "amp_head"])
        self.assertEqual(report["amp_state_dim"], 31)
        self.assertEqual(report["nonfinite_tensor_count"], 0)

    def test_missing_amp_or_nonfinite_state_fails(self) -> None:
        payload = self._payload()
        payload.pop("terrain_curriculum_state")
        payload["amp_discriminator_state_dict"]["net.0.weight"][0, 0] = float("nan")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            torch.save(payload, path)

            report = audit_checkpoint(path, expected_manifest_sha256="a" * 64)

        self.assertFalse(report["valid"])
        self.assertGreater(report["nonfinite_tensor_count"], 0)
        self.assertIn("terrain_curriculum_state", report["missing_keys"])


if __name__ == "__main__":
    unittest.main()
