#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a stair-policy checkpoint initialized from a flat policy actor.")
    parser.add_argument("--flat_checkpoint", required=True)
    parser.add_argument("--template_checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--flat_obs_prefix",
        action="store_true",
        help="Copy the flat actor into the leading observation columns of a larger actor input.",
    )
    args = parser.parse_args()

    flat = torch.load(args.flat_checkpoint, weights_only=False, map_location="cpu")
    template = torch.load(args.template_checkpoint, weights_only=False, map_location="cpu")
    flat_state = flat["model_state_dict"]
    stair_state = template["model_state_dict"]

    for key, flat_value in flat_state.items():
        if not key.startswith("actor."):
            continue
        if key not in stair_state:
            continue
        stair_value = stair_state[key]
        if stair_value.shape == flat_value.shape:
            stair_state[key] = flat_value.clone()
        elif key == "actor.0.weight" and stair_value.shape[0] == flat_value.shape[0]:
            transferred = torch.zeros_like(stair_value)
            if args.flat_obs_prefix:
                transferred[:, : flat_value.shape[1]] = flat_value
            else:
                transferred[:, : flat_value.shape[1]] = flat_value
            stair_state[key] = transferred
        else:
            raise RuntimeError(f"Cannot transfer {key}: flat={tuple(flat_value.shape)} stair={tuple(stair_value.shape)}")

    if "std" in flat_state and "std" in stair_state and flat_state["std"].shape == stair_state["std"].shape:
        stair_state["std"] = torch.clamp(flat_state["std"].clone(), max=0.35)
    elif "log_std" in flat_state and "log_std" in stair_state and flat_state["log_std"].shape == stair_state["log_std"].shape:
        stair_state["log_std"] = torch.clamp(flat_state["log_std"].clone(), max=torch.log(torch.tensor(0.35)))

    template["model_state_dict"] = stair_state
    template["iter"] = 0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(template, output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
