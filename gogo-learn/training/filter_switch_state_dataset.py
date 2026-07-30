#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter collected switch-state datasets by stability criteria.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min_step", type=int, default=40)
    parser.add_argument("--max_abs_yaw", type=float, default=0.25)
    parser.add_argument("--max_abs_pitch", type=float, default=0.25)
    parser.add_argument("--max_abs_roll", type=float, default=0.20)
    parser.add_argument("--min_x", type=float, default=0.68)
    parser.add_argument("--max_x", type=float, default=0.86)
    args = parser.parse_args()

    data = torch.load(args.input, weights_only=False, map_location="cpu")
    root_pos = data["root_pos_local"]
    gravity = data["projected_gravity"]
    mask = (
        (data["episode_step"] >= args.min_step)
        & (root_pos[:, 0] >= args.min_x)
        & (root_pos[:, 0] <= args.max_x)
        & (data["yaw"].abs() <= args.max_abs_yaw)
        & (gravity[:, 0].abs() <= args.max_abs_pitch)
        & (gravity[:, 1].abs() <= args.max_abs_roll)
    )
    filtered = {key: value[mask].clone() for key, value in data.items()}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(filtered, output)
    print(f"input={args.input}")
    print(f"output={output}")
    print(f"kept={int(mask.sum())} total={int(mask.numel())}")
    if int(mask.sum()) > 0:
        for key, tensor in {
            "x": filtered["root_pos_local"][:, 0],
            "z": filtered["root_pos_local"][:, 2],
            "yaw": filtered["yaw"],
            "pitch": filtered["projected_gravity"][:, 0],
            "roll": filtered["projected_gravity"][:, 1],
            "vx": filtered["root_vel_w"][:, 0],
            "wz": filtered["root_vel_w"][:, 5],
            "step": filtered["episode_step"].to(torch.float32),
        }.items():
            print(
                f"{key}_mean={tensor.mean().item():.4f} "
                f"{key}_p05={torch.quantile(tensor, 0.05).item():.4f} "
                f"{key}_p50={torch.quantile(tensor, 0.50).item():.4f} "
                f"{key}_p95={torch.quantile(tensor, 0.95).item():.4f}"
            )


if __name__ == "__main__":
    main()
