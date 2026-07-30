#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot 12-joint torque and velocity curves from a MuJoCo CSV log.")
    parser.add_argument("--log", type=Path, default=Path("teleop_logs/mujoco_position_controller_gui_live.csv"))
    parser.add_argument("--seconds", type=float, default=20.0, help="Plot the last N seconds. Use 0 for the full log.")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/joint_plots"))
    parser.add_argument("--prefix", default="mujoco_position_controller")
    return parser


def _read_rows(path: Path, seconds: float) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        header = reader.fieldnames or []
    if seconds > 0.0 and rows:
        end_time = float(rows[-1]["time_s"])
        rows = [row for row in rows if float(row["time_s"]) >= end_time - seconds]
    return header, rows


def _joint_names(header: list[str]) -> list[str]:
    return [name[: -len("_vel_rad_s")] for name in header if name.endswith("_vel_rad_s")]


def _plot_grid(rows: list[dict[str, str]], joints: list[str], suffix: str, ylabel: str, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time_values = [float(row["time_s"]) for row in rows]
    if time_values:
        t0 = time_values[0]
        time_values = [value - t0 for value in time_values]

    fig, axes = plt.subplots(4, 3, figsize=(16, 10), sharex=True)
    for axis, joint in zip(axes.flat, joints):
        values = [float(row[f"{joint}_{suffix}"]) for row in rows]
        axis.plot(time_values, values, linewidth=1.0)
        axis.axhline(0.0, color="black", linewidth=0.5, alpha=0.35)
        if suffix == "actuator_force_nm":
            axis.axhline(0.686466, color="red", linewidth=0.7, alpha=0.45)
            axis.axhline(-0.686466, color="red", linewidth=0.7, alpha=0.45)
        axis.set_title(joint, fontsize=10)
        axis.grid(True, alpha=0.25)
        axis.set_ylabel(ylabel)
    for axis in axes[-1, :]:
        axis.set_xlabel("time (s)")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> int:
    args = _build_parser().parse_args()
    header, rows = _read_rows(args.log, args.seconds)
    if not rows:
        raise RuntimeError(f"no rows found in {args.log}")

    joints = _joint_names(header)
    torque_path = args.output_dir / f"{args.prefix}_torque_last{int(args.seconds)}s.png"
    velocity_path = args.output_dir / f"{args.prefix}_velocity_last{int(args.seconds)}s.png"
    _plot_grid(rows, joints, "actuator_force_nm", "torque (Nm)", torque_path)
    _plot_grid(rows, joints, "vel_rad_s", "velocity (rad/s)", velocity_path)
    print(f"torque_plot={torque_path}")
    print(f"velocity_plot={velocity_path}")
    print(f"rows={len(rows)}")
    print(f"time_window={float(rows[0]['time_s']):.3f}-{float(rows[-1]['time_s']):.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
