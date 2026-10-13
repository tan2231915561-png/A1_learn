"""Restore the observation timing used to train a DreamWaQ checkpoint."""

from __future__ import annotations

from pathlib import Path

import yaml


def apply_checkpoint_history(saved: dict, checkpoint_path: str | Path, env_cfg, policy_cfg) -> None:
    """Select checkpoint timing before play creates its observation buffers.

    Learned weight shapes cannot distinguish the legacy five-frame inclusive
    input from the corrected six-frame source. New checkpoints embed the
    contract; old runs have it in params/agent.yaml.
    """
    contract = saved.get("dreamwaq_observation_contract")
    if contract is None:
        agent_path = Path(checkpoint_path).parent / "params" / "agent.yaml"
        if agent_path.is_file():
            # BaseLoader accepts IsaacLab's tuple tags without constructing objects.
            agent = yaml.load(agent_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
            contract = agent.get("policy") if isinstance(agent, dict) else None
    if not isinstance(contract, dict) or "history_includes_current" not in contract:
        if getattr(policy_cfg, "reconstruction_target_group", None) is not None:
            raise ValueError(
                "DreamWaQ checkpoint has no history contract; keep its params/agent.yaml beside the model."
            )
        return

    inclusive = str(contract["history_includes_current"]).lower()
    if inclusive not in {"true", "false"}:
        raise ValueError(f"invalid history contract history_includes_current: {inclusive!r}")
    length = int(contract["history_length"])
    if length <= 0 or int(contract["current_obs_dim"]) != policy_cfg.current_obs_dim:
        raise ValueError("checkpoint history contract does not match the current observation dimensions")
    policy_cfg.history_length = length
    policy_cfg.history_includes_current = inclusive == "true"
    target = contract.get("reconstruction_target_group")
    policy_cfg.reconstruction_target_group = None if target in {None, "null"} else target
    source_length = length + int(policy_cfg.history_includes_current)
    history_group = getattr(policy_cfg, "history_obs_group", "policy")
    getattr(env_cfg.observations, history_group).history_length = source_length
    print(
        f"[INFO] Checkpoint history: {source_length} source frames; "
        f"CENet excludes current={policy_cfg.history_includes_current}", flush=True,
    )
