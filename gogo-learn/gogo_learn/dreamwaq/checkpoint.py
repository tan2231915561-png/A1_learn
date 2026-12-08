"""Restore the observation timing used to train a DreamWaQ checkpoint."""

from __future__ import annotations

from pathlib import Path

import yaml


def apply_checkpoint_history(saved: dict, checkpoint_path: str | Path, env_cfg, policy_cfg,
                             *, restore_history: bool = True) -> None:
    """Select checkpoint timing before play creates its observation buffers.

    Learned weight shapes cannot distinguish the legacy five-frame inclusive
    input from the corrected six-frame source. New checkpoints embed the
    contract; old runs have it in params/agent.yaml.
    Training may explicitly retain its corrected task timing/clean target with
    restore_history=False while restoring the checkpoint's structural metadata.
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
    conditioning_group = contract.get("actor_conditioning_group")
    if conditioning_group in {None, "None", "null"}:
        conditioning_group = None
    if conditioning_group != getattr(policy_cfg, "actor_conditioning_group", None):
        raise ValueError("Actor conditioning does not match the task used to train the checkpoint")
    if restore_history:
        policy_cfg.history_length = length
        policy_cfg.history_includes_current = inclusive == "true"
        target = contract.get("reconstruction_target_group")
        policy_cfg.reconstruction_target_group = None if target in {None, "null"} else target
    for key in ("cenet_sample_velocity", "actor_cenet_mode"):
        if key in contract:
            value = contract[key]
            if key == "cenet_sample_velocity":
                if str(value).lower() not in {"true", "false"}:
                    raise ValueError("invalid checkpoint cenet_sample_velocity")
                value = str(value).lower() == "true"
            elif value not in {"sample", "deterministic"}:
                raise ValueError("invalid checkpoint actor_cenet_mode")
            if not restore_history and hasattr(policy_cfg, key) and getattr(policy_cfg, key) != value:
                raise ValueError(
                    f"checkpoint {key}={value!r} conflicts with requested training stage; "
                    "use the matching stage's migrated checkpoint"
                )
            setattr(policy_cfg, key, value)
    if "privileged_critic_contract" in saved:
        from .privileged_checkpoint import PRIVILEGED_CRITIC_CONTRACT
        if saved["privileged_critic_contract"] != PRIVILEGED_CRITIC_CONTRACT:
            raise ValueError("unknown privileged critic contract")
        from isaaclab_ext.a1_locomotion.privileged_critic_env_cfg import enable_privileged_critic
        enable_privileged_critic(env_cfg)
    source_length = policy_cfg.history_length + int(policy_cfg.history_includes_current)
    history_group = getattr(policy_cfg, "history_obs_group", "policy")
    getattr(env_cfg.observations, history_group).history_length = source_length
    print(
        f"[INFO] {'Checkpoint' if restore_history else 'Training task'} history: {source_length} source frames; "
        f"CENet excludes current={policy_cfg.history_includes_current}", flush=True,
    )
