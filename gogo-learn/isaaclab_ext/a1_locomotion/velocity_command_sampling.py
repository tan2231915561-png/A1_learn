"""Pure PyTorch categorical velocity command sampling."""

from __future__ import annotations

import torch


CATEGORY_PROBABILITIES = (0.10, 0.20, 0.15, 0.20, 0.15, 0.20)


def sample_velocity_categories(
    count: int,
    *,
    device: str | torch.device,
    lin_vel_x: tuple[float, float],
    lin_vel_y: tuple[float, float],
    ang_vel_z: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities = torch.tensor(CATEGORY_PROBABILITIES, device=device)
    category = torch.multinomial(probabilities, count, replacement=True)
    command = torch.zeros(count, 3, device=device)

    def fill(mask: torch.Tensor, axis: int, limits: tuple[float, float]) -> None:
        size = int(mask.sum().item())
        if size:
            command[mask, axis] = torch.empty(size, device=device).uniform_(*limits)

    pure_x = category == 1
    pure_y = category == 2
    pure_yaw = category == 3
    planar = category == 4
    mixed = category == 5
    fill(pure_x | planar | mixed, 0, lin_vel_x)
    fill(pure_y | planar | mixed, 1, lin_vel_y)
    fill(pure_yaw | mixed, 2, ang_vel_z)
    return command, category
