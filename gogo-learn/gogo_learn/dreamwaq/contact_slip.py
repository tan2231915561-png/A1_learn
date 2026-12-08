"""Optional loaded-foot slip cost with selectable recovery components."""
from __future__ import annotations

import torch

from .terrain_posture import recovery_gate, simple_terrain_mask


def contact_foot_slip(
    env,
    asset_cfg,
    sensor_cfg,
    command_name: str = 'base_velocity',
    contact_threshold: float = 5.,
    speed_deadband: float = .03,
    complex_scale: float = .25,
    linear_threshold: float = .05,
    yaw_threshold: float = .1,
    use_tilt_gate: bool = False,
    use_vertical_velocity_gate: bool = False,
) -> torch.Tensor:
    """Sum excess world planar foot speed under current vertical load.

    RewardManager applies the negative weight and dt. Current contact avoids
    charging a newly lifted foot for a previous support frame. The deadband
    allows small rolling/compliance motion; no gait phase or foothold is imposed.
    Tilt and base vertical velocity do not release loaded-foot sliding by default.
    Angular-motion, episode-start and push-recovery gates remain active; either
    omitted component can be restored with its explicit parameter.
    """
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    loaded = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > contact_threshold
    velocity = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    excess_speed = (velocity.norm(dim=-1) - speed_deadband).clamp_min(0.)
    raw = (excess_speed * loaded).sum(dim=1)
    command = env.command_manager.get_command(command_name)
    moving = ((command[:, :2].norm(dim=1) > linear_threshold)
              | (command[:, 2].abs() > yaw_threshold))
    simple = simple_terrain_mask(env).to(dtype=raw.dtype)
    terrain_scale = complex_scale + (1. - complex_scale) * simple
    gate = recovery_gate(
        env, asset_cfg, use_tilt_gate=use_tilt_gate,
        use_vertical_velocity_gate=use_vertical_velocity_gate,
    )
    return raw * moving * terrain_scale * gate
