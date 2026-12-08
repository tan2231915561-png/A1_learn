"""The GoGoBot v2 reference clock shared by data collection and inference."""

import math

import torch

REFERENCE_FREQUENCY_HZ = (0.55, 1.25)
FULL_COMMAND_RAMP_S = 0.25


def advance_reference_gait(phase, effective, requested, caps, dt, *, command_caps=None):
    """Advance phase in reference units and limit demand to the task's command range."""
    command_caps = caps if command_caps is None else command_caps
    max_speed = (command_caps / caps).max()
    speed = (effective / caps).abs().sum(dim=-1).clamp(max=max_speed)
    low, high = REFERENCE_FREQUENCY_HZ
    frequency = torch.where(speed > 0.0, low + (high - low) * speed, 0.0)
    next_phase = (phase + frequency * dt).remainder(1.0)

    demand = requested / command_caps
    demand = demand / demand.abs().sum(dim=-1, keepdim=True).clamp_min(1.0)
    demand = demand * command_caps
    distance = ((demand - effective) / caps).abs().sum(dim=-1, keepdim=True)
    alpha = (dt / FULL_COMMAND_RAMP_S) / distance.clamp_min(dt / FULL_COMMAND_RAMP_S)
    next_command = torch.where(alpha >= 1.0, demand, torch.lerp(effective, demand, alpha))
    next_phase = next_phase.masked_fill((next_command == 0).all(dim=-1), 0.0)
    return next_phase, next_command


def gait_actor_input(phase, commands, caps, *, expose_phase):
    """Pack the normalized desired velocity and the optional clock features."""
    radians = phase * (2.0 * math.pi)
    clock = torch.stack((radians.sin(), radians.cos()), dim=-1)
    if not expose_phase:
        clock = torch.zeros_like(clock)
    return torch.cat((commands / caps, clock), dim=-1)
