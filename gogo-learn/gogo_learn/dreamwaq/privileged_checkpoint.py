"""Explicit, non-destructive 235D -> 261D continuation checkpoint migration."""

from __future__ import annotations

from copy import deepcopy

import torch

PRIVILEGED_CRITIC_CONTRACT = {
    "version": 1, "legacy_prefix_dim": 235, "critic_dim": 261,
    "appended_terms": [["mean_static_friction", 1], ["mean_restitution", 1],
                       ["p_gain_multiplier", 12], ["d_gain_multiplier", 12]],
    "joint_order": "articulation_native",
}


def migrate_privileged_checkpoint(saved: dict, *, sample_encoding: bool = False) -> dict:
    """Append zero-connected critic inputs and optionally add velocity variance.

    Actor/velocity/context means, old normalization, AMP and curriculum states
    are preserved. Adam moments cannot be resumed after changing these shapes.
    """
    result = deepcopy(saved)
    state = result["model_state_dict"]
    weight = state["critic.net.0.weight"]
    width = weight.shape[1]
    if width not in (235, 261):
        raise ValueError(f"expected a 235D or 261D continuation critic, got {width}")
    if width == 261 and saved.get("privileged_critic_contract") != PRIVILEGED_CRITIC_CONTRACT:
        raise ValueError("261D checkpoint has an unknown privileged observation layout")
    if width == 235:
        state["critic.net.0.weight"] = torch.cat((weight, weight.new_zeros(weight.shape[0], 26)), dim=1)
        for suffix, fill in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
            key = f"critic_obs_normalizer.{suffix}"
            if key in state:
                old = state[key]
                if old.shape != (1, 235):
                    raise ValueError(f"unexpected critic normalizer shape: {key} {old.shape}")
                state[key] = torch.cat((old, old.new_full((1, 26), fill)), dim=1)
    head_keys = [key for key in state if key.startswith("cenet.encoder.") and key.endswith(".weight")]
    head = max(head_keys, key=lambda key: int(key.split(".")[2]))
    output_dim = state[head].shape[0]
    if output_dim not in (35, 38):
        raise ValueError(f"expected CENet output width 35 or 38, got {output_dim}")
    if output_dim == 38 and not sample_encoding:
        raise ValueError("refusing to discard an existing velocity variance head")
    if sample_encoding and output_dim == 35:
        # state_dict has both cenet.* and actor.cenet.* aliases of the same module.
        for key in list(state):
            if key.endswith(head):
                old = state[key]
                state[key] = torch.cat((old[:3], old.new_zeros(3, old.shape[1]), old[3:]), dim=0)
            elif key.endswith(head.replace(".weight", ".bias")):
                old = state[key]
                state[key] = torch.cat((old[:3], old.new_full((3,), -5.0), old[3:]), dim=0)
    contract = result.setdefault("dreamwaq_observation_contract", {})
    if not all(key in contract for key in ("history_length", "history_includes_current", "current_obs_dim")):
        raise ValueError("checkpoint needs its original DreamWaQ history contract before migration")
    contract.update(cenet_sample_velocity=sample_encoding,
                    actor_cenet_mode="sample" if sample_encoding else "deterministic")
    result["privileged_critic_contract"] = deepcopy(PRIVILEGED_CRITIC_CONTRACT)
    result["requires_optimizer_reset"] = True
    result.pop("optimizer_state_dict", None)
    result.pop("cenet_optimizer_state_dict", None)
    return result
