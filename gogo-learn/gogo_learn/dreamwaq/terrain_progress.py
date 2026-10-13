"""Decisions for episodes with a fixed directional traversal command."""

from __future__ import annotations

import torch


def traversal_outcome(
    *, progress: torch.Tensor, expected_distance: torch.Tensor, eligible: torch.Tensor,
    active: torch.Tensor, terminated: torch.Tensor, timed_out: torch.Tensor,
    crossing_distance: float,
) -> dict[str, torch.Tensor]:
    safe_timeout = active & timed_out & ~terminated
    promote = safe_timeout & eligible & (progress > crossing_distance)
    stalled = safe_timeout & eligible & (expected_distance >= 1.0) & (progress < 0.5 * expected_distance) & ~promote
    failed = active & terminated
    return {"promote": promote, "demote": failed | stalled, "stalled": stalled, "failed": failed}
