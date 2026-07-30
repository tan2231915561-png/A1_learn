#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))


def main() -> int:
    task = os.environ.get("GOGO_TASK", "Gogo-A1-DreamWaQ-Rough-v0")
    num_envs = os.environ.get("GOGO_NUM_ENVS", "4096")
    max_iterations = os.environ.get("GOGO_MAX_ITERATIONS", "1000")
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
    if os.environ.get("GOGO_RESUME", "0") in {"1", "true", "True"}:
        cmd.append("--resume")
    load_run = os.environ.get("GOGO_LOAD_RUN")
    if load_run:
        cmd.extend(["--load_run", load_run])
    checkpoint = os.environ.get("GOGO_CHECKPOINT")
    if checkpoint:
        cmd.extend(["--checkpoint", checkpoint])
    run_name = os.environ.get("GOGO_RUN_NAME")
    if run_name:
        cmd.extend(["--run_name", run_name])
    experiment_name = os.environ.get("GOGO_EXPERIMENT_NAME")
    if experiment_name:
        cmd.extend(["--experiment_name", experiment_name])
    seed = os.environ.get("GOGO_SEED")
    if seed:
        cmd.extend(["--seed", seed])

    env = os.environ.copy()
    env.pop("CONDA_PREFIX", None)
    env.pop("CONDA_DEFAULT_ENV", None)
    env.pop("CONDA_PROMPT_MODIFIER", None)
    env["TERM"] = env.get("TERM", "xterm")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    return subprocess.call(cmd, cwd=str(ISAACLAB), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
