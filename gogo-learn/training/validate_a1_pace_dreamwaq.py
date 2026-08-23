"""Validate the immutable DreamWaQ + PACE continuation checkpoint and RSL-RL runtime."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

import torch


EXPECTED_CHECKPOINT_SHA256 = "e4d829c9b21ed35b662b09b05c74f4551860057a0cfc2cf8a186070df6938b18"
EXPECTED_ITERATION = 998
EXPECTED_CENET_SHAPES = ((128, 225), (64, 128), (35, 64))
EXPECTED_ACTOR_INPUT_SHAPE = (512, 64)
EXPECTED_CRITIC_INPUT_SHAPE = (512, 235)
EXPECTED_RSL_RL_VERSION = "3.0.1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(f"{label} mismatch: expected {expected!r}, got {actual!r}")


def validate_runtime() -> dict[str, Any]:
    from rsl_rl.storage import RolloutStorage

    version = importlib.metadata.version("rsl-rl-lib")
    _require_equal("rsl-rl-lib version", version, EXPECTED_RSL_RL_VERSION)
    if not hasattr(RolloutStorage, "add_transitions"):
        raise ValueError("RSL-RL RolloutStorage.add_transitions is missing")
    return {"rsl_rl_version": version, "rollout_storage_add_transitions": True}


def validate_checkpoint(checkpoint_path: str | Path) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint_path}")

    checkpoint_sha256 = _sha256(checkpoint_path)
    _require_equal("checkpoint SHA-256", checkpoint_sha256, EXPECTED_CHECKPOINT_SHA256)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    _require_equal("checkpoint keys", set(checkpoint), {"model_state_dict", "optimizer_state_dict", "iter", "infos"})
    _require_equal("checkpoint iteration", checkpoint["iter"], EXPECTED_ITERATION)

    state = checkpoint["model_state_dict"]
    cenet_shapes = tuple(tuple(state[f"cenet.encoder.{index}.weight"].shape) for index in (0, 2, 4))
    actor_input_shape = tuple(state["_actor_core.net.0.weight"].shape)
    critic_input_shape = tuple(state["critic.net.0.weight"].shape)
    _require_equal("CENet encoder shapes", cenet_shapes, EXPECTED_CENET_SHAPES)
    _require_equal("actor input shape", actor_input_shape, EXPECTED_ACTOR_INPUT_SHAPE)
    _require_equal("critic input shape", critic_input_shape, EXPECTED_CRITIC_INPUT_SHAPE)

    optimizer_state_count = len(checkpoint["optimizer_state_dict"].get("state", {}))
    if optimizer_state_count == 0:
        raise ValueError("checkpoint optimizer state is empty")

    return {
        "path": str(checkpoint_path),
        "sha256": checkpoint_sha256,
        "iteration": checkpoint["iter"],
        "cenet_shapes": [list(shape) for shape in cenet_shapes],
        "actor_input_shape": list(actor_input_shape),
        "critic_input_shape": list(critic_input_shape),
        "optimizer_state_count": optimizer_state_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps({"runtime": validate_runtime(), "checkpoint": validate_checkpoint(args.checkpoint)}, indent=2))


if __name__ == "__main__":
    main()
