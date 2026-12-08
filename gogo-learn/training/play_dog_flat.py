#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))


def main() -> int:
    task = os.environ.get("GOGO_TASK", "Gogo-Dog-Servo-Flat-Fast-Elegant-Play-v1")
    checkpoint = os.environ.get("GOGO_CHECKPOINT")
    play_steps = os.environ.get("GOGO_PLAY_STEPS", "512")
    cmd = [
        str(ISAACLAB / "isaaclab.sh"),
        "-p",
        str(REPO_ROOT / "training/isaaclab_play.py"),
        "--task",
        task,
        "--num_envs",
        os.environ.get("GOGO_NUM_ENVS", "16"),
        "--headless",
    ]
    if checkpoint:
        cmd.extend(["--checkpoint", checkpoint])

    env = os.environ.copy()
    env.pop("CONDA_PREFIX", None)
    env.pop("CONDA_DEFAULT_ENV", None)
    env.pop("CONDA_PROMPT_MODIFIER", None)
    env["TERM"] = env.get("TERM", "xterm")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    env["GOGO_PLAY_STEPS"] = play_steps
    return subprocess.call(cmd, cwd=str(ISAACLAB), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
