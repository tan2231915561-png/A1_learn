"""Bounded, nonnegative landing rewards for omnidirectional A1 motion."""
from __future__ import annotations

import torch


def feet_air_time_positive(
    env,
    command_name: str,
    sensor_cfg,
    threshold: float = .20,
    max_air_time: float = .35,
    linear_threshold: float = .05,
    yaw_threshold: float = .10,
) -> torch.Tensor:
    """Credit completed flights, including turns; short flights never lose reward.

    The upper bound prevents increasing flight duration from increasing reward
    indefinitely. This measures air time, not terrain-relative foot clearance.
    Configuration wiring validates the finite bounds before simulation starts.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(
        env.step_dt, abs_tol=max(1.e-6, env.step_dt * 1.e-4)
    )[:, sensor_cfg.body_ids]
    air_time = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    credit = (air_time - threshold).clamp(min=0., max=max_air_time - threshold)
    command = env.command_manager.get_command(command_name)
    moving = (command[:, :2].norm(dim=1) > linear_threshold) | (command[:, 2].abs() > yaw_threshold)
    return (credit * first_contact).sum(dim=1) * moving
