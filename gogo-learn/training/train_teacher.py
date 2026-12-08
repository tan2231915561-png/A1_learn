#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))


def main() -> int:
    task = os.environ.get("GOGO_TASK", "Gogo-A1-Flat-Student-v0")
    num_envs = os.environ.get("GOGO_NUM_ENVS", "2048")
    max_iterations = os.environ.get("GOGO_MAX_ITERATIONS", "300")
    cmd = [
        str(ISAACLAB / "isaaclab.sh"),
        "-p",
        str(REPO_ROOT / "training/isaaclab_train.py"),
        "--task",
        task,
        "--num_envs",
        num_envs,
        "--max_iterations",
        max_iterations,
        "--headless",
    ]
    env = os.environ.copy()
    env.pop("CONDA_PREFIX", None)
    env.pop("CONDA_DEFAULT_ENV", None)
    env.pop("CONDA_PROMPT_MODIFIER", None)
    env["TERM"] = env.get("TERM", "xterm")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    return subprocess.call(cmd, cwd=str(ISAACLAB), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
