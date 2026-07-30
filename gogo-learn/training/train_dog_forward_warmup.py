#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))


def main() -> int:
    task = os.environ.get("GOGO_TASK", "Gogo-Dog-Servo-Flat-Forward-Warmup-v0")
    num_envs = os.environ.get("GOGO_NUM_ENVS", "2048")
    max_iterations = os.environ.get("GOGO_MAX_ITERATIONS", "2500")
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

    env = os.environ.copy()
    for key in list(env):
        if key.startswith("CONDA") or key.startswith("_CONDA"):
            env.pop(key, None)
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "VIRTUAL_ENV",
        "VIRTUAL_ENV_PROMPT",
        "ROS_PYTHON_VERSION",
        "ROS_DISTRO",
        "ROS_VERSION",
        "AMENT_PREFIX_PATH",
        "COLCON_PREFIX_PATH",
    ):
        env.pop(key, None)
    env["TERM"] = env.get("TERM", "xterm")
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.setdefault("GOGO_DOG_DC_ACTION_MODEL", "0")
    env.setdefault("GOGO_RUN_NAME", "dog_forward_warmup_dc_off")
    return subprocess.call(cmd, cwd=str(REPO_ROOT), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
