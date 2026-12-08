"""Pure PyTorch categorical velocity command sampling."""

from __future__ import annotations

import torch


CATEGORY_PROBABILITIES = (0.10, 0.20, 0.15, 0.20, 0.15, 0.20)


def _sample_nonzero_uniform(
    size: int,
    limits: tuple[float, float],
    min_abs: float,
    *,
    device: str | torch.device,
) -> torch.Tensor:
    low, high = (float(limits[0]), float(limits[1]))
    if low > high:
        raise ValueError(f"invalid range: {limits!r}")
    if low == 0.0 and high == 0.0:
        return torch.zeros(size, device=device)
    threshold = max(0.0, float(min_abs))
    negative_length = max(0.0, min(high, -threshold) - low)
    positive_length = max(0.0, high - max(low, threshold))
    total_length = negative_length + positive_length
    if total_length <= 0.0:
        raise ValueError(f"range {limits!r} cannot provide values with |value| >= {threshold}")

    if negative_length > 0.0 and positive_length > 0.0:
        choose_negative = torch.rand(size, device=device) < 0.5
    else:
        choose_negative = torch.full((size,), negative_length > 0.0, dtype=torch.bool, device=device)
    lower = torch.where(
        choose_negative,
        torch.full((size,), low, device=device),
        torch.full((size,), max(low, threshold), device=device),
    )
    upper = torch.where(
        choose_negative,
        torch.full((size,), min(high, -threshold), device=device),
        torch.full((size,), high, device=device),
    )
    return lower + (upper - lower) * torch.rand(size, device=device)


def sample_velocity_categories(
    count: int,
    *,
    device: str | torch.device,
    lin_vel_x: tuple[float, float],
    lin_vel_y: tuple[float, float],
    ang_vel_z: tuple[float, float],
    min_abs_x: float = 0.0,
    min_abs_y: float = 0.0,
    min_abs_yaw: float = 0.0,
    probabilities: tuple[float, ...] = CATEGORY_PROBABILITIES,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(probabilities) != len(CATEGORY_PROBABILITIES):
        raise ValueError(f"expected six category probabilities, got {len(probabilities)}")
    probability_tensor = torch.tensor(probabilities, dtype=torch.float32, device=device)
    if torch.any(probability_tensor < 0.0) or float(probability_tensor.sum().item()) <= 0.0:
        raise ValueError("category probabilities must be non-negative with a positive sum")
    probability_tensor /= probability_tensor.sum()
    category = torch.multinomial(probability_tensor, count, replacement=True)
    command = torch.zeros(count, 3, device=device)

    def fill(mask: torch.Tensor, axis: int, limits: tuple[float, float], min_abs: float) -> None:
        size = int(mask.sum().item())
        if size:
            command[mask, axis] = _sample_nonzero_uniform(size, limits, min_abs, device=device)

    pure_x = category == 1
    pure_y = category == 2
    pure_yaw = category == 3
    planar = category == 4
    mixed = category == 5
    fill(pure_x | planar | mixed, 0, lin_vel_x, min_abs_x)
    fill(pure_y | planar | mixed, 1, lin_vel_y, min_abs_y)
    fill(pure_yaw | mixed, 2, ang_vel_z, min_abs_yaw)
    return command, category
