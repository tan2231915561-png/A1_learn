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


def _quantize_weight_per_row(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    max_abs = weight.abs().amax(dim=1)
    scales = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
    quantized = torch.round(weight / scales[:, None]).clamp(-127, 127).to(torch.int8)
    return quantized, scales.to(torch.float32)


def _dynamic_quantize(vector: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    max_abs = vector.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
    quantized = torch.round(vector / scale).clamp(-127, 127).to(torch.int8)
    return quantized, scale.squeeze(-1).to(torch.float32)


def _run_fp32(layers: list[dict[str, torch.Tensor]], obs: torch.Tensor) -> torch.Tensor:
    x = obs
    for index, layer in enumerate(layers):
        x = x @ layer["weight"].t() + layer["bias"]
        if index < len(layers) - 1:
            x = torch.relu(x)
    return x


def _run_int8_reference(layers: list[dict[str, torch.Tensor]], obs: torch.Tensor) -> torch.Tensor:
    x = obs
    for index, layer in enumerate(layers):
        qx, x_scale = _dynamic_quantize(x)
        qx_i32 = qx.to(torch.int32)
        qw_i32 = layer["qweight"].to(torch.int32)
        acc = qx_i32 @ qw_i32.t()
        y = acc.to(torch.float32) * x_scale[:, None] * layer["wscale"][None, :] + layer["bias"]
        if index < len(layers) - 1:
            y = torch.relu(y)
        x = y
    return x


def _c_int8_array(name: str, values: torch.Tensor) -> str:
    flat = values.reshape(-1).tolist()
    chunks = []
    for start in range(0, len(flat), 16):
        chunks.append("    " + ", ".join(str(int(v)) for v in flat[start : start + 16]))
    body = ",\n".join(chunks)
    return f"const int8_t {name}[{len(flat)}] = {{\n{body}\n}};\n"


def _c_float_array(name: str, values: torch.Tensor) -> str:
    flat = values.reshape(-1).tolist()
    chunks = []
    for start in range(0, len(flat), 8):
        chunks.append("    " + ", ".join(f"{float(v):.9g}f" for v in flat[start : start + 8]))
    body = ",\n".join(chunks)
    return f"const float {name}[{len(flat)}] = {{\n{body}\n}};\n"


def _generate_header(layers: list[dict[str, torch.Tensor]], checkpoint: Path, checksum: int) -> str:
    dims = [layers[0]["weight"].shape[1]] + [layer["weight"].shape[0] for layer in layers]
    return f"""#pragma once

#include <stdint.h>

#define GOGO_POLICY_OBS_DIM {dims[0]}
#define GOGO_POLICY_ACTION_DIM {dims[-1]}
#define GOGO_POLICY_LAYER_COUNT {len(layers)}
#define GOGO_POLICY_HIDDEN_DIM {dims[1]}
#define GOGO_POLICY_CHECKSUM 0x{checksum:08x}u

extern const char gogo_policy_checkpoint[];
extern const int8_t gogo_policy_l0_weight[{dims[1] * dims[0]}];
extern const float gogo_policy_l0_weight_scale[{dims[1]}];
extern const float gogo_policy_l0_bias[{dims[1]}];
extern const int8_t gogo_policy_l1_weight[{dims[2] * dims[1]}];
extern const float gogo_policy_l1_weight_scale[{dims[2]}];
extern const float gogo_policy_l1_bias[{dims[2]}];
extern const int8_t gogo_policy_l2_weight[{dims[3] * dims[2]}];
extern const float gogo_policy_l2_weight_scale[{dims[3]}];
extern const float gogo_policy_l2_bias[{dims[3]}];
extern const int8_t gogo_policy_l3_weight[{dims[4] * dims[3]}];
extern const float gogo_policy_l3_weight_scale[{dims[4]}];
extern const float gogo_policy_l3_bias[{dims[4]}];
"""


def _generate_source(layers: list[dict[str, torch.Tensor]], checkpoint: Path) -> str:
    parts = [
        '#include "a1_policy_model.h"\n\n',
        f'const char gogo_policy_checkpoint[] = "{checkpoint}";\n\n',
    ]
    for index, layer in enumerate(layers):
        parts.append(_c_int8_array(f"gogo_policy_l{index}_weight", layer["qweight"]))
        parts.append("\n")
        parts.append(_c_float_array(f"gogo_policy_l{index}_weight_scale", layer["wscale"]))
        parts.append("\n")
        parts.append(_c_float_array(f"gogo_policy_l{index}_bias", layer["bias"]))
        parts.append("\n")
    return "".join(parts)


def _load_layers(checkpoint: Path) -> list[dict[str, torch.Tensor]]:
    data = torch.load(checkpoint, map_location="cpu")
    state = data["model_state_dict"]
    layers = []
    for weight_key, bias_key in LAYER_KEYS:
        weight = state[weight_key].detach().to(torch.float32).contiguous()
        bias = state[bias_key].detach().to(torch.float32).contiguous()
        qweight, wscale = _quantize_weight_per_row(weight)
        layers.append({"weight": weight, "bias": bias, "qweight": qweight, "wscale": wscale})
    return layers


def _checksum(layers: list[dict[str, torch.Tensor]]) -> int:
    digest = hashlib.sha256()
    for layer in layers:
        digest.update(layer["qweight"].numpy().tobytes())
        digest.update(layer["wscale"].numpy().tobytes())
        digest.update(layer["bias"].numpy().tobytes())
    return int.from_bytes(digest.digest()[:4], byteorder="little")


def _validate(layers: list[dict[str, torch.Tensor]], samples: int, seed: int) -> dict[str, float | int]:
    generator = torch.Generator().manual_seed(seed)
    obs_dim = layers[0]["weight"].shape[1]
    obs = torch.randn(samples, obs_dim, generator=generator)
    fp32 = _run_fp32(layers, obs)
    int8 = _run_int8_reference(layers, obs)
    error = (fp32 - int8).abs()
    return {
        "samples": samples,
        "obs_dim": obs_dim,
        "action_dim": layers[-1]["weight"].shape[0],
        "mean_abs_error": float(error.mean().item()),
        "max_abs_error": float(error.max().item()),
        "p95_abs_error": float(torch.quantile(error.reshape(-1), 0.95).item()),
        "fp32_action_abs_max": float(fp32.abs().max().item()),
        "int8_action_abs_max": float(int8.abs().max().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a trained A1 actor to ESP32-S3 INT8 C arrays.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("deployment/esp32s3/models"))
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    layers = _load_layers(args.checkpoint)
    checksum = _checksum(layers)
    report = _validate(layers, args.samples, args.seed)
    report["checkpoint"] = str(args.checkpoint)
    report["checksum"] = f"0x{checksum:08x}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "a1_policy_model.h").write_text(
        _generate_header(layers, args.checkpoint, checksum), encoding="utf-8"
    )
    (args.out_dir / "a1_policy_model.c").write_text(_generate_source(layers, args.checkpoint), encoding="utf-8")
    (args.out_dir / "policy_int8_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
