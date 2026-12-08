"""Actual A1 material summaries and per-joint actuator gain ratios for the critic."""

from __future__ import annotations

import torch


def cache_material_properties(asset) -> torch.Tensor:
    """Refresh after material randomization, avoiding a PhysX CPU read each step.

    Unlike Go2's shared material, A1 randomizes each collision shape. The two
    scalar inputs are means over shapes (static friction and restitution).
    Dynamic friction remains a separate physical parameter, not another input.
    """
    materials = asset.root_physx_view.get_material_properties()
    summary = materials[..., (0, 2)].mean(dim=1).to(device=asset.device).clone()
    if not torch.isfinite(summary).all():
        raise ValueError("critic material properties must be finite")
    asset._gogo_critic_material_summary = summary
    return summary


def _materials(env, asset_name: str) -> torch.Tensor:
    asset = env.scene[asset_name]
    summary = getattr(asset, "_gogo_critic_material_summary", None)
    return cache_material_properties(asset) if summary is None else summary


def material_friction(env, asset_name: str = "robot") -> torch.Tensor:
    return _materials(env, asset_name)[:, :1]


def material_restitution(env, asset_name: str = "robot") -> torch.Tensor:
    return _materials(env, asset_name)[:, 1:2]


def joint_gain_multipliers(env, gain: str, asset_name: str = "robot") -> torch.Tensor:
    """Read explicit actuator gains, in native articulation joint order.

    Explicit PACE actuator gains are not the zero gains sent to PhysX. The
    immutable default_joint_* tensors supply the nominal fitted A1 gains.
    """
    if gain not in {"stiffness", "damping"}:
        raise ValueError("gain must be stiffness or damping")
    asset = env.scene[asset_name]
    nominal = getattr(asset.data, f"default_joint_{gain}")
    actual = nominal.clone()
    for actuator in asset.actuators.values():
        actual[:, actuator.joint_indices] = getattr(actuator, gain)
    # A nominal zero gain has no meaningful multiplicative perturbation.
    return torch.where(nominal.abs() > 1e-8, actual / nominal.clamp_min(1e-8), torch.ones_like(actual))
