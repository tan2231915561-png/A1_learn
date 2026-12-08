from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "isaaclab_ext/a1_locomotion/pace_manifest_actuator_cfg.py"
SNAPSHOT_ROOT = Path(r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot")
PACE_ROOT = SNAPSHOT_ROOT / "pace-sim2real"
PACE_MANIFEST = PACE_ROOT / "logs/pace/a1/26_08_13_14-55-03/a1_pace_fit_manifest.posthoc.json"
OLD_WINDOWS_MANIFEST = Path(
    r"D:\NVIDIA\projects\A1_Base\a1_motor_id_flow_20260726_clean\results\fit"
) / "a1_pace_fit_manifest.posthoc.json"


def load_manifest_module():
    if not MODULE_PATH.is_file():
        raise AssertionError(f"missing production module: {MODULE_PATH}")
    spec = importlib.util.spec_from_file_location("pace_manifest_actuator_cfg_under_test", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError(f"cannot import production module: {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class PaceDreamWaQManifestTest(unittest.TestCase):
    def test_windows_launchers_lock_artifacts_and_disable_external_latency(self) -> None:
        repository_root = Path(__file__).resolve().parents[2]
        launchers = {
            "run_windows_pace_dreamwaq_play.cmd": "Gogo-A1-PACE-DreamWaQ-MidRough-Play-v0",
            "run_windows_pace_dreamwaq_train.cmd": "Gogo-A1-PACE-DreamWaQ-MidRough-v0",
        }

        for launcher_name, task_id in launchers.items():
            source = (repository_root / launcher_name).read_text(encoding="utf-8")
            self.assertIn(task_id, source)
            self.assertIn("rsl_rl_3_0_1", source)
            self.assertIn("model_998.pt", source)
            self.assertIn("mean_199.pt", source)
            self.assertIn("pace_actuator.py", source)
            self.assertIn('set "GOGO_A1_LATENCY_MODEL=0"', source)

        test_source = (repository_root / "run_windows_pace_dreamwaq_tests.cmd").read_text(encoding="utf-8")
        self.assertIn("rsl_rl_3_0_1", test_source)
        self.assertIn('pushd "%GOGO%"', test_source)
        self.assertIn('-m unittest discover -s tests -p "test_*.py"', test_source)

    def test_from_scratch_ab_launcher_cannot_resume_a_checkpoint(self) -> None:
        repository_root = Path(__file__).resolve().parents[2]
        source = (repository_root / "run_windows_pace_dreamwaq_ab_from_scratch.cmd").read_text(encoding="utf-8")

        for forbidden in ("model_998.pt", "--resume", "--checkpoint", "GOGO_RESUME_PATH"):
            self.assertNotIn(forbidden, source)
        self.assertIn("GOGO_MAX_ITERATIONS=2", source)
        self.assertIn("FlatStart-OnlineRMS-v0", source)
        self.assertIn("FlatStart-FixedScale-v0", source)

    def test_manifest_pace_tasks_are_distinct_from_legacy_pace_tasks(self) -> None:
        from training.isaaclab_train import _is_manifest_pace_dreamwaq_task

        self.assertTrue(_is_manifest_pace_dreamwaq_task("Gogo-A1-PACE-DreamWaQ-MidRough-v0"))
        self.assertFalse(_is_manifest_pace_dreamwaq_task("Gogo-A1-PACE-Flat-Robust-v0"))
        self.assertFalse(_is_manifest_pace_dreamwaq_task("Gogo-A1-DreamWaQ-MidRough-v0"))

    def test_snapshot_manifest_and_mean_are_exact(self) -> None:
        module = load_manifest_module()

        evidence = module.load_fitted_a1_evidence(PACE_MANIFEST, pace_repository_root=PACE_ROOT)

        self.assertEqual(
            evidence.fit_manifest_sha256,
            "2cc635eec142e3a1b209906e2cb8bb4cbd0024faef80299a370de89def36aed8",
        )
        self.assertEqual(
            evidence.mean_sha256,
            "b2a0b709ffa74ff745d58e43034deaa7692458eacb20a1524cc7cb7ba9b41287",
        )
        self.assertEqual(evidence.mean_path.name, "mean_199.pt")
        self.assertEqual(len(evidence.joint_order), 12)

    def test_semantically_identical_manifest_with_different_hash_is_rejected(self) -> None:
        module = load_manifest_module()

        with tempfile.TemporaryDirectory() as temporary_directory:
            altered_manifest = Path(temporary_directory) / PACE_MANIFEST.name
            altered_manifest.write_bytes(PACE_MANIFEST.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "manifest SHA"):
                module.load_fitted_a1_evidence(altered_manifest, pace_repository_root=PACE_ROOT)

    def test_windows_local_7120_mean_is_rejected(self) -> None:
        module = load_manifest_module()

        with self.assertRaises(ValueError):
            module.load_fitted_a1_evidence(OLD_WINDOWS_MANIFEST, pace_repository_root=PACE_ROOT)


if __name__ == "__main__":
    unittest.main()
