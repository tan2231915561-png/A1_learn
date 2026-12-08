#!/usr/bin/env python3
"""审计 DreamWaQ+AMP checkpoint 的完整性和有限性。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


REQUIRED_KEYS = (
    "model_state_dict",
    "optimizer_state_dict",
    "cenet_optimizer_state_dict",
    "terrain_curriculum_state",
    "amp_discriminator_state_dict",
    "amp_normalizer_state_dict",
    "amp_state_dim",
    "amp_manifest_sha256",
)


def _walk_tensors(value: Any, path: str = "root"):
    if torch.is_tensor(value):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _walk_tensors(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _walk_tensors(item, f"{path}[{index}]")


def audit_checkpoint(path: str | Path, *, expected_manifest_sha256: str | None = None) -> dict[str, Any]:
    checkpoint_path = Path(path).expanduser().resolve()
    report: dict[str, Any] = {
        "path": str(checkpoint_path),
        "valid": False,
        "missing_keys": [],
        "nonfinite_tensor_count": 0,
        "nonfinite_tensor_paths": [],
        "optimizer_group_names": [],
        "amp_state_dim": None,
        "iteration": None,
    }
    try:
        loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as exc:  # pragma: no cover - CLI error path
        report["load_error"] = f"{type(exc).__name__}: {exc}"
        return report
    if not isinstance(loaded, dict):
        report["load_error"] = "checkpoint root is not a dictionary"
        return report

    missing = [key for key in REQUIRED_KEYS if key not in loaded]
    report["missing_keys"] = missing
    report["amp_state_dim"] = loaded.get("amp_state_dim")
    report["iteration"] = loaded.get("iter")
    groups = loaded.get("optimizer_state_dict", {}).get("param_groups", [])
    if isinstance(groups, list):
        report["optimizer_group_names"] = [group.get("name") for group in groups if isinstance(group, dict)]

    for tensor_path, tensor in _walk_tensors(loaded):
        if not bool(torch.isfinite(tensor).all()):
            report["nonfinite_tensor_count"] += 1
            if len(report["nonfinite_tensor_paths"]) < 20:
                report["nonfinite_tensor_paths"].append(tensor_path)

    manifest = loaded.get("amp_manifest_sha256")
    manifest_ok = expected_manifest_sha256 is None or manifest == expected_manifest_sha256
    report["manifest_hash_match"] = manifest_ok
    report["valid"] = (
        not missing
        and report["nonfinite_tensor_count"] == 0
        and int(report["amp_state_dim"] or 0) == 31
        and report["optimizer_group_names"] == ["actor_critic", "amp_trunk", "amp_head"]
        and manifest_ok
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--manifest-sha256", default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = audit_checkpoint(args.checkpoint, expected_manifest_sha256=args.manifest_sha256)
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
