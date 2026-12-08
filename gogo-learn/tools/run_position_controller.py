#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gogo_learn.position_controller import MotionCommand, OpenLoopPositionController


PRESET_COMMANDS = {
    "stand": MotionCommand(0.0, 0.0, 0.0),
    "forward": MotionCommand(0.12, 0.0, 0.0),
    "backward": MotionCommand(-0.10, 0.0, 0.0),
    "left": MotionCommand(0.0, 0.10, 0.0),
    "right": MotionCommand(0.0, -0.10, 0.0),
    "yaw_left": MotionCommand(0.0, 0.0, 0.70),
    "yaw_right": MotionCommand(0.0, 0.0, -0.70),
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate pure joint-position targets for the custom servo dog."
    )
    parser.add_argument("--config", default="configs/a1_interface.toml", help="Robot interface TOML.")
    parser.add_argument(
        "--command",
        choices=tuple(PRESET_COMMANDS),
        default="forward",
        help="Preset body-frame command.",
    )
    parser.add_argument("--vx", type=float, default=None, help="Override forward velocity command in m/s.")
    parser.add_argument("--vy", type=float, default=None, help="Override left velocity command in m/s.")
    parser.add_argument("--yaw_rate", type=float, default=None, help="Override yaw-rate command in rad/s.")
    parser.add_argument("--dt", type=float, default=0.02, help="Control step in seconds.")
    parser.add_argument("--steps", type=int, default=100, help="Number of control steps to generate.")
    parser.add_argument("--phase", type=float, default=0.0, help="Initial gait phase in [0, 1).")
    parser.add_argument(
        "--rate_limit",
        type=float,
        default=6.0,
        help="Joint target rate limit in rad/s. Use 0 to disable.",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV output path.")
    return parser


def _resolve_command(args: argparse.Namespace) -> MotionCommand:
    preset = PRESET_COMMANDS[args.command]
    return MotionCommand(
        vx=preset.vx if args.vx is None else args.vx,
        vy=preset.vy if args.vy is None else args.vy,
        yaw_rate=preset.yaw_rate if args.yaw_rate is None else args.yaw_rate,
    )


def _write_csv(path: Path, rows: list[list[float | str]], header: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> int:
    args = _build_parser().parse_args()
    controller = OpenLoopPositionController.from_config(
        args.config,
        rate_limit_rad_per_s=None if args.rate_limit <= 0.0 else args.rate_limit,
    )
    controller.reset(args.phase)
    command = _resolve_command(args)

    rows: list[list[float | str]] = []
    last_targets = controller.nominal_targets
    for step in range(args.steps):
        last_targets = controller.advance(args.dt, command)
        rows.append([step, step * args.dt, controller.phase, *last_targets])

    header = ["step", "time_s", "phase", *controller.joint_names]
    if args.csv is not None:
        _write_csv(args.csv, rows, header)

    print(f"command=({command.vx:+.3f}, {command.vy:+.3f}, {command.yaw_rate:+.3f})")
    print(f"frequency={controller.gait_frequency(command):.3f} Hz phase={controller.phase:.3f}")
    print("joint targets at final step:")
    for name, value in zip(controller.joint_names, last_targets):
        print(f"  {name:18s} {value:+.4f}")
    if args.csv is not None:
        print(f"csv={args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
