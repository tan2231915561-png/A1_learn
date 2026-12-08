#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))


def _latest_checkpoint(log_root: Path) -> Path:
    runs = [path for path in log_root.iterdir() if path.is_dir()]
    if not runs:
        raise FileNotFoundError(f"no run directories found under {log_root}")
    latest_run = max(runs, key=lambda path: path.stat().st_mtime)
    checkpoints = sorted(
        latest_run.glob("model_*.pt"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    if not checkpoints:
        raise FileNotFoundError(f"no model_*.pt checkpoints found under {latest_run}")
    return checkpoints[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Export and short-run a Gogo A1 RSL-RL policy.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--task", default=os.environ.get("GOGO_TASK", "Gogo-A1-Flat-Student-Play-v0"))
    parser.add_argument("--num-envs", default=os.environ.get("GOGO_NUM_ENVS", "16"))
    parser.add_argument("--play-steps", default=os.environ.get("GOGO_PLAY_STEPS", "512"))
    args = parser.parse_args()

    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = _latest_checkpoint(ISAACLAB / "logs/rsl_rl/gogo_a1_flat_student")

    cmd = [
        str(ISAACLAB / "isaaclab.sh"),
        "-p",
        str(REPO_ROOT / "training/isaaclab_play.py"),
        "--task",
        args.task,
        "--num_envs",
        str(args.num_envs),
        "--headless",
        "--checkpoint",
        str(checkpoint),
    ]
    env = os.environ.copy()
    env.pop("CONDA_PREFIX", None)
    env.pop("CONDA_DEFAULT_ENV", None)
    env.pop("CONDA_PROMPT_MODIFIER", None)
    env["TERM"] = env.get("TERM", "xterm")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    env["GOGO_PLAY_STEPS"] = str(args.play_steps)
    return subprocess.call(cmd, cwd=str(ISAACLAB), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
