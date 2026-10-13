"""按指定速度命令批量采集 A1 Convex MPC AMP 专家轨迹。"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


COMMANDS = [
    *[(f"forward_{v:.1f}", v, 0.0, 0.0) for v in (0.3, 0.6, 0.9, 1.2, 1.5)],
    *[(f"backward_{v:.1f}", -v, 0.0, 0.0) for v in (0.3, 0.6, 0.9, 1.2, 1.5)],
    *[(f"lateral_left_{v:.1f}", 0.0, v, 0.0) for v in (0.1, 0.2, 0.3, 0.4, 0.5)],
    *[(f"lateral_right_{v:.1f}", 0.0, -v, 0.0) for v in (0.1, 0.2, 0.3, 0.4, 0.5)],
    *[(f"turn_left_{v:.1f}", 0.0, 0.0, v) for v in (0.2, 0.3, 0.4)],
    *[(f"turn_right_{v:.1f}", 0.0, 0.0, -v) for v in (0.2, 0.3, 0.4)],
    ("mixed_forward_left", 0.6, 0.3, 0.3),
    ("mixed_forward_right", 0.6, -0.3, -0.3),
    ("mixed_backward_left", -0.6, 0.3, 0.3),
    ("mixed_backward_right", -0.6, -0.3, -0.3),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpc-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--collector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--warmup", type=float, default=3.0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=None)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    end = len(COMMANDS) if args.count is None else min(len(COMMANDS), args.start + args.count)
    for name, vx, vy, yaw in COMMANDS[args.start:end]:
        output = args.output / f"{name}.jsonl"
        print(f"COLLECT {name} vx={vx} vy={vy} yaw={yaw}", flush=True)
        command = [
            str(args.python), str(args.collector), "--name", name,
            "--vx", str(vx), "--vy", str(vy), "--yaw", str(yaw),
            "--duration", str(args.duration), "--warmup", str(args.warmup),
            "--output", str(output),
        ]
        completed = subprocess.run(command, cwd=args.mpc_root, check=False)
        if completed.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f"collection failed or empty output: {name}")
    print(f"COLLECTION_COMPLETE count={end - args.start} output={args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
