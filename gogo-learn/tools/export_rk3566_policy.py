#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


LAYER_KEYS = [
    ("actor.0.weight", "actor.0.bias"),
    ("actor.2.weight", "actor.2.bias"),
    ("actor.4.weight", "actor.4.bias"),
    ("actor.6.weight", "actor.6.bias"),
]


def _c_float_array(name: str, values: torch.Tensor) -> str:
    flat = values.reshape(-1).tolist()
    chunks = []
    for start in range(0, len(flat), 8):
        chunks.append("    " + ", ".join(f"{float(v):.9g}f" for v in flat[start : start + 8]))
    body = ",\n".join(chunks)
    return f"const float {name}[{len(flat)}] = {{\n{body}\n}};\n"


def _load_layers(checkpoint: Path) -> list[dict[str, torch.Tensor]]:
    data = torch.load(checkpoint, map_location="cpu")
    state = data["model_state_dict"]
    layers = []
    for weight_key, bias_key in LAYER_KEYS:
        weight = state[weight_key].detach().to(torch.float32).contiguous()
        bias = state[bias_key].detach().to(torch.float32).contiguous()
        layers.append({"weight": weight, "bias": bias})
    return layers


def _checksum(layers: list[dict[str, torch.Tensor]]) -> int:
    digest = hashlib.sha256()
    for layer in layers:
        digest.update(layer["weight"].numpy().tobytes())
        digest.update(layer["bias"].numpy().tobytes())
    return int.from_bytes(digest.digest()[:4], byteorder="little")


def _run_fp32(layers: list[dict[str, torch.Tensor]], obs: torch.Tensor) -> torch.Tensor:
    x = obs
    for index, layer in enumerate(layers):
        x = x @ layer["weight"].t() + layer["bias"]
        if index < len(layers) - 1:
            x = torch.relu(x)
    return torch.clamp(x, -1.0, 1.0)


def _generate_header(layers: list[dict[str, torch.Tensor]], checksum: int) -> str:
    dims = [layers[0]["weight"].shape[1]] + [layer["weight"].shape[0] for layer in layers]
    if len(dims) != 5 or len(set(dims[1:4])) != 1:
        raise ValueError(f"expected 4-layer MLP with equal hidden dims, got dims={dims}")

    return f"""#pragma once

#include <stdint.h>

#define GOGO_RK_POLICY_OBS_DIM {dims[0]}
#define GOGO_RK_POLICY_ACTION_DIM {dims[-1]}
#define GOGO_RK_POLICY_LAYER_COUNT {len(layers)}
#define GOGO_RK_POLICY_HIDDEN_DIM {dims[1]}
#define GOGO_RK_POLICY_CHECKSUM 0x{checksum:08x}u

extern const char gogo_rk_policy_checkpoint[];
extern const float gogo_rk_policy_l0_weight[{dims[1] * dims[0]}];
extern const float gogo_rk_policy_l0_bias[{dims[1]}];
extern const float gogo_rk_policy_l1_weight[{dims[2] * dims[1]}];
extern const float gogo_rk_policy_l1_bias[{dims[2]}];
extern const float gogo_rk_policy_l2_weight[{dims[3] * dims[2]}];
extern const float gogo_rk_policy_l2_bias[{dims[3]}];
extern const float gogo_rk_policy_l3_weight[{dims[4] * dims[3]}];
extern const float gogo_rk_policy_l3_bias[{dims[4]}];
"""


def _generate_source(layers: list[dict[str, torch.Tensor]], checkpoint: Path) -> str:
    parts = [
        '#include "a1_policy_model_fp32.h"\n\n',
        f'const char gogo_rk_policy_checkpoint[] = "{checkpoint}";\n\n',
    ]
    for index, layer in enumerate(layers):
        parts.append(_c_float_array(f"gogo_rk_policy_l{index}_weight", layer["weight"]))
        parts.append("\n")
        parts.append(_c_float_array(f"gogo_rk_policy_l{index}_bias", layer["bias"]))
        parts.append("\n")
    return "".join(parts)


def _validate(layers: list[dict[str, torch.Tensor]], samples: int, seed: int) -> dict[str, float | int]:
    generator = torch.Generator().manual_seed(seed)
    obs_dim = layers[0]["weight"].shape[1]
    obs = torch.randn(samples, obs_dim, generator=generator)
    actions = _run_fp32(layers, obs)
    return {
        "samples": samples,
        "obs_dim": obs_dim,
        "action_dim": layers[-1]["weight"].shape[0],
        "action_abs_mean": float(actions.abs().mean().item()),
        "action_abs_max": float(actions.abs().max().item()),
        "action_clip_fraction": float((actions.abs() >= 1.0).to(torch.float32).mean().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a trained A1 actor to RK3566 FP32 C arrays.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("deployment/rk3566/models"))
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    layers = _load_layers(args.checkpoint)
    checksum = _checksum(layers)
    report = _validate(layers, args.samples, args.seed)
    report["checkpoint"] = str(args.checkpoint)
    report["checksum"] = f"0x{checksum:08x}"
    report["backend"] = "fp32_c"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "a1_policy_model_fp32.h").write_text(_generate_header(layers, checksum), encoding="utf-8")
    (args.out_dir / "a1_policy_model_fp32.c").write_text(_generate_source(layers, args.checkpoint), encoding="utf-8")
    (args.out_dir / "policy_fp32_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
