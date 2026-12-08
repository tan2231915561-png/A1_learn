from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / "training" / "start_dreamwaq_flat_wasd.ps1"


@unittest.skipUnless(os.name == "nt", "Windows PowerShell launcher")
class WasdLauncherDeviceTest(unittest.TestCase):
    def run_launcher(self, *arguments: str) -> dict:
        with tempfile.TemporaryDirectory(prefix="dreamwaq launcher ") as directory:
            run = Path(directory)
            for name in ("model_9.pt", "model_100.pt", "model_export.pt"):
                (run / name).touch()
            result = subprocess.run(
                [
                    "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(LAUNCHER), "-Checkpoint", str(run), "-DryRun",
                    *arguments,
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            launch = json.loads(result.stdout)
            self.assertEqual(Path(launch["Checkpoint"]).name, "model_100.pt")
            return launch

    def test_single_dog_launcher_defaults_to_cpu(self) -> None:
        arguments = self.run_launcher()["Arguments"]
        self.assertIn("--device", arguments)
        self.assertEqual(arguments[arguments.index("--device") + 1], "cpu")
        self.assertEqual(arguments[arguments.index("--num_envs") + 1], "1")

    def test_explicit_cuda_device_reaches_python(self) -> None:
        arguments = self.run_launcher("-Device", "cuda:0")["Arguments"]
        self.assertIn("--device", arguments)
        self.assertEqual(arguments[arguments.index("--device") + 1], "cuda:0")


if __name__ == "__main__":
    unittest.main()
