#!/usr/bin/env python3
"""Migrate a local A1 checkpoint and verify unchanged inference/value outputs."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from tensordict import TensorDict
import yaml

from gogo_learn.dreamwaq.model import DreamWaQActorCritic
from gogo_learn.dreamwaq.privileged_checkpoint import migrate_privileged_checkpoint


def _decode(value):
    if isinstance(value, dict):
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if value in ("null", "true", "false"):
        return {"null": None, "true": True, "false": False}[value]
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _restore_source_history_contract(source: dict, policy_cfg: dict) -> None:
    """Recover legacy timing from its saved run configuration before migration."""
    if source.get("dreamwaq_observation_contract") is not None:
        return
    keys = ("history_length", "history_includes_current", "current_obs_dim")
    if not all(key in policy_cfg for key in keys):
        raise ValueError("source policy configuration has no complete DreamWaQ history contract")
    source["dreamwaq_observation_contract"] = {
        **{key: policy_cfg[key] for key in keys},
        "reconstruction_target_group": policy_cfg.get("reconstruction_target_group"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-encoding", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve() == args.checkpoint.resolve():
        parser.error("output must be a new checkpoint path")
    source = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    agent_path = args.checkpoint.parent / "params/agent.yaml"
    if "migration_policy_config" in source:
        cfg = dict(source["migration_policy_config"])
    elif agent_path.is_file():
        cfg = _decode(yaml.load(agent_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader))["policy"]
    else:
        parser.error("source needs params/agent.yaml or embedded migration_policy_config")
    cfg.pop("class_name", None)
    _restore_source_history_contract(source, cfg)
    converted = migrate_privileged_checkpoint(source, sample_encoding=args.sample_encoding)
    new_cfg = dict(cfg, cenet_sample_velocity=args.sample_encoding,
                   actor_cenet_mode="sample" if args.sample_encoding else "deterministic")
    batch = 32
    width = source["model_state_dict"]["critic.net.0.weight"].shape[1]
    history_width = cfg["current_obs_dim"] * (cfg["history_length"] + int(cfg["history_includes_current"]))
    torch.manual_seed(161026)
    obs = TensorDict({"policy": torch.randn(batch, history_width), "critic": torch.randn(batch, width),
                      "cenet_target": torch.randn(batch, 45)}, batch_size=[batch])
    new_obs = obs.clone()
    if width == 235:
        new_obs["critic"] = torch.cat((obs["critic"], torch.randn(batch, 26)), dim=-1)
    groups = {"policy": ["policy"], "critic": ["critic"]}
    old = DreamWaQActorCritic(obs, groups, 12, **cfg).eval()
    new = DreamWaQActorCritic(new_obs, groups, 12, **new_cfg).eval()
    old.load_state_dict(source["model_state_dict"], strict=True)
    new.load_state_dict(converted["model_state_dict"], strict=True)
    with torch.no_grad():
        old_actions, new_actions = old.act_inference(obs), new.act_inference(new_obs)
        old_values, new_values = old.evaluate(obs), new.evaluate(new_obs)
    torch.testing.assert_close(new_actions, old_actions, rtol=1e-5, atol=1e-6)
    # Appended zero columns can change float32 GEMM accumulation order slightly.
    torch.testing.assert_close(new_values, old_values, rtol=1e-5, atol=1e-5)
    converted["migration_policy_config"] = new_cfg
    report = {"source": str(args.checkpoint.resolve()), "output": str(args.output.resolve()),
              "critic_dim": 261, "sample_encoding": args.sample_encoding, "source_iteration": source["iter"],
              "inference_max_abs_difference": float((new_actions-old_actions).abs().max()),
              "value_max_abs_difference": float((new_values-old_values).abs().max()),
              "optimizer_reset_required": True, "amp_preserved": "amp_discriminator_state_dict" in converted}
    converted["migration_report"] = report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(converted, args.output)
    args.output.with_suffix(".migration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
