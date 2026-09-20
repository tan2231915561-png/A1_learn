"""IsaacGym DreamWaQ+AMP 的纯张量状态合同。"""

from __future__ import annotations

import torch


AMP_STATE_DIM = 43
AMP_TRANSITION_DIM = 86


def _check_component(value: torch.Tensor, width: int, name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim == 0 or value.shape[-1] != width:
        raise ValueError(f"{name} must have last dimension {width}, got {tuple(value.shape)}")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")


def _broadcast_components(*components: tuple[torch.Tensor, int, str]) -> list[torch.Tensor]:
    for value, width, name in components:
        _check_component(value, width, name)
    batch_shape = torch.broadcast_shapes(*(value.shape[:-1] for value, _, _ in components))
    return [value.expand(*batch_shape, width) for value, width, _ in components]


def pack_amp_state(
    dof_pos: torch.Tensor,
    foot_pos: torch.Tensor,
    base_lin_vel: torch.Tensor,
    base_ang_vel: torch.Tensor,
    dof_vel: torch.Tensor,
    base_height: torch.Tensor,
) -> torch.Tensor:
    """按参考 IsaacGym 顺序打包 43 维 AMP state。"""
    values = _broadcast_components(
        (dof_pos, 12, "dof_pos"),
        (foot_pos, 12, "foot_pos"),
        (base_lin_vel, 3, "base_lin_vel"),
        (base_ang_vel, 3, "base_ang_vel"),
        (dof_vel, 12, "dof_vel"),
        (base_height, 1, "base_height"),
    )
    state = torch.cat(values, dim=-1)
    if state.shape[-1] != AMP_STATE_DIM or not torch.isfinite(state).all():
        raise ValueError(f"AMP state must be finite {AMP_STATE_DIM}D")
    return state


def pack_amp_transition(state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
    """拼接当前/下一 AMP state，返回 62 维判别器 transition。"""
    if not isinstance(state, torch.Tensor) or not isinstance(next_state, torch.Tensor):
        raise TypeError("state and next_state must be torch.Tensor")
    if state.shape != next_state.shape or state.ndim == 0 or state.shape[-1] != AMP_STATE_DIM:
        raise ValueError(
            f"state and next_state must have equal shape ending in {AMP_STATE_DIM}, "
            f"got {tuple(state.shape)} and {tuple(next_state.shape)}"
        )
    if not torch.isfinite(state).all() or not torch.isfinite(next_state).all():
        raise ValueError("AMP transition must contain only finite values")
    transition = torch.cat((state, next_state), dim=-1)
    if transition.shape[-1] != AMP_TRANSITION_DIM:
        raise ValueError(f"AMP transition must be {AMP_TRANSITION_DIM}D")
    return transition


def replace_terminal_next_state(
    next_state: torch.Tensor,
    terminal_state: torch.Tensor,
    done: torch.Tensor,
) -> torch.Tensor:
    """用 reset 前的 terminal state 替换已结束环境的下一帧。"""
    if (
        not isinstance(next_state, torch.Tensor)
        or not isinstance(terminal_state, torch.Tensor)
        or not isinstance(done, torch.Tensor)
    ):
        raise TypeError("next_state, terminal_state and done must be torch.Tensor")
    if next_state.shape != terminal_state.shape or next_state.ndim == 0 or next_state.shape[-1] != AMP_STATE_DIM:
        raise ValueError(
            f"next_state and terminal_state must have equal shape ending in {AMP_STATE_DIM}, "
            f"got {tuple(next_state.shape)} and {tuple(terminal_state.shape)}"
        )
    if done.shape != next_state.shape[:-1]:
        raise ValueError(
            f"done must match state batch shape {tuple(next_state.shape[:-1])}, got {tuple(done.shape)}"
        )
    if not torch.isfinite(next_state).all() or not torch.isfinite(terminal_state).all():
        raise ValueError("AMP terminal transition must contain only finite values")
    return torch.where(done.to(dtype=torch.bool).unsqueeze(-1), terminal_state, next_state)


__all__ = [
    "AMP_STATE_DIM",
    "AMP_TRANSITION_DIM",
    "pack_amp_state",
    "pack_amp_transition",
    "replace_terminal_next_state",
]


