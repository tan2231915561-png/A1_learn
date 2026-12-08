from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gogo_learn.dreamwaq.amp_contract import AMP_STATE_DIM
from gogo_learn.dreamwaq.amp_style import AMPExpertDataset


class MpcAmpDreamWaQCompatibilityTest(unittest.TestCase):
    def test_amp_runner_defaults_to_the_current_actual_state_manifest(self) -> None:
        config_path = Path(__file__).resolve().parents[1] / "isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py"
        source = config_path.read_text(encoding="utf-8")
        self.assertIn(
            "data/amp/a1_pace_mpc_actual_complete_ramps_20261008_015343/manifest.json", source
        )

    def test_dreamwaq_loader_accepts_v3_manifest_and_uses_saved_amp_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = np.arange(4 * AMP_STATE_DIM, dtype=np.float32).reshape(4, AMP_STATE_DIM)
            transition = np.concatenate((state[:-1], state[1:]), axis=1)
            np.savez_compressed(
                root / "forward_slow_000.npz",
                amp_state=state,
                amp_transition=transition,
                joint_pos=np.zeros((4, 12), dtype=np.float32),
                joint_vel=np.zeros((4, 12), dtype=np.float32),
                root_height=np.zeros(4, dtype=np.float32),
                base_lin_vel=np.zeros((4, 3), dtype=np.float32),
                base_ang_vel=np.zeros((4, 3), dtype=np.float32),
            )
            manifest = {
                "schema": "gogo_a1_pace_amp/v3",
                "amp_state_source": "actual_robot_state",
                "amp_state_dim": 31,
                "amp_transition_dim": 62,
                "styles": {"forward_slow": ["forward_slow_000.npz"]},
                "motions": [{"name": "forward_slow_000", "style": "forward_slow", "output": "forward_slow_000.npz"}],
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            dataset = AMPExpertDataset(manifest_path, device="cpu")

        self.assertEqual(dataset.state_dim, AMP_STATE_DIM)
        self.assertEqual(dataset._all_states.shape, (3, AMP_STATE_DIM))
        np.testing.assert_array_equal(dataset._all_states.numpy(), state[:-1])
        np.testing.assert_array_equal(dataset._all_next_states.numpy(), state[1:])

    def test_amp_loader_rejects_v3_manifest_without_actual_state_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = np.zeros((2, AMP_STATE_DIM), dtype=np.float32)
            np.savez_compressed(root / "motion.npz", amp_state=state)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps({
                    "schema": "gogo_a1_pace_amp/v3",
                    "amp_state_dim": 31,
                    "amp_transition_dim": 62,
                    "styles": {"forward_slow": ["motion.npz"]},
                }),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "actual_robot_state"):
                AMPExpertDataset(manifest_path, device="cpu")


if __name__ == "__main__":
    unittest.main()
