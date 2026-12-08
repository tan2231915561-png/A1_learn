#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))
PLAY_SCRIPT = REPO_ROOT / "training/isaaclab_teleop_play.py"
DEFAULT_TASK = "Gogo-A1-PACE-Paper-Flat-Speed-Impact-Play-v0"
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "logs/rsl_rl/gogo_a1_pace_paper_flat_speed_impact_v0"
    / "2026-07-29_02-28-28_pace_reentry_transition_from5973_20260729/model_6200.pt"
)


def _has_option(args: list[str], option: str) -> bool:
    return any(arg == option or arg.startswith(f"{option}=") for arg in args)


def main() -> None:
    args = list(sys.argv[1:])
    # IsaacLab's launcher may otherwise inherit the currently activated conda
    # environment and select a Python that does not have IsaacLab installed.
    for name in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PROMPT_MODIFIER"):
        os.environ.pop(name, None)

    os.environ.setdefault("A1_MOTOR_ID_ROOT", "/home/cb/a1_motor_id_flow_20260726_clean")
    os.environ.setdefault("GOGO_A1_LATENCY_MODEL", "1")
    os.environ.setdefault("GOGO_A1_MAX_COMMAND_DELAY_MS", os.environ.get("A1_PACE_COMMAND_DELAY_MS", "7.0"))
    os.environ.setdefault("GOGO_A1_MAX_SENSOR_DELAY_MS", os.environ.get("A1_PACE_SENSOR_DELAY_MS", "0.0"))
    os.environ.setdefault("GOGO_SKIP_EXPORT", "1")
    os.environ.setdefault("GOGO_EPISODE_LENGTH_S", "300.0")
    os.environ.setdefault("GOGO_TELEOP_VX", "1.90")
    os.environ.setdefault("GOGO_TELEOP_VX_FORWARD", "1.90")
    os.environ.setdefault("GOGO_TELEOP_VX_BACKWARD", "1.90")
    os.environ.setdefault("GOGO_TELEOP_VY", "0.75")
    os.environ.setdefault("GOGO_TELEOP_VY_LIMIT", "0.75")
    os.environ.setdefault("GOGO_TELEOP_WZ", "1.10")
    os.environ.setdefault("GOGO_TELEOP_WZ_LIMIT", "1.10")

    pythonpath = os.environ.get("PYTHONPATH", "")
    paths = [str(REPO_ROOT)]
    if pythonpath:
        paths.append(pythonpath)
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)

    if not _has_option(args, "--task"):
        args = ["--task", DEFAULT_TASK, *args]
    if not _has_option(args, "--checkpoint"):
        args.extend(["--checkpoint", str(DEFAULT_CHECKPOINT)])
    if not _has_option(args, "--num_envs"):
        args.extend(["--num_envs", "1"])

    isaaclab_sh = ISAACLAB / "isaaclab.sh"
    os.execv(str(isaaclab_sh), [str(isaaclab_sh), "-p", str(PLAY_SCRIPT), *args])


if __name__ == "__main__":
    main()
