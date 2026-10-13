"""GO2 startup motor zero-offset sampling for the isolated continuation trial."""

from __future__ import annotations

import math

import torch


def randomize_go2_motor_zero_offset(
    env,
    env_ids,
    asset_name: str = "robot",
    actuator_name: str = "base_legs",
    offset_range: tuple[float, float] = (-0.035, 0.035),
) -> None:
    lower, upper = offset_range
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError("Motor zero-offset bounds must be finite and ordered")
    actuator = env.scene[asset_name].actuators[actuator_name]
    offsets = actuator.encoder_bias.clone()
    if env_ids is None:
        env_ids = slice(None)
    selected = offsets[env_ids]
    # Replace fitted bias, rather than randomizing around its nonzero center.
    offsets[env_ids] = torch.empty_like(selected).uniform_(lower, upper)
    actuator.update_encoder_bias(offsets)
