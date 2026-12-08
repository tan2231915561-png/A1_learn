"""Per-instance IsaacLab buffer adapters without per-append host synchronization."""
from __future__ import annotations

from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _adapter_type(base):
    class FastCircularBuffer(base):
        @property
        def max_length(self) -> int:
            # IsaacLab's _max_len is constructor-constant, including after reset.
            return self._cached_capacity

        def append(self, data: torch.Tensor):
            if data.shape[0] != self.batch_size:
                raise ValueError(f"The input data has '{data.shape[0]}' batch size while expecting '{self.batch_size}'")
            data = data.to(self._device)
            # Preserve the parent's casts and indexed-assignment errors on
            # mixed-dtype streams instead of promoting all stored history.
            if self._buffer is not None and data.dtype != self._buffer.dtype:
                return super().append(data)
            if self._buffer is None:
                self._pointer = -1
                self._buffer = torch.empty((self.max_length, *data.shape), dtype=data.dtype, device=self._device)
            self._pointer = (self._pointer + 1) % self.max_length
            self._buffer[self._pointer] = data
            first = (self._num_pushes == 0).reshape(1, self.batch_size, *((1,) * (data.ndim - 1)))
            self._buffer.copy_(torch.where(first, data.unsqueeze(0), self._buffer))
            self._num_pushes += 1

    return FastCircularBuffer


def upgrade_circular_buffer(buffer):
    """Retain an existing buffer's state; the source object's type is untouched."""
    if hasattr(buffer, '_cached_capacity'):
        return buffer
    capacity = buffer.max_length
    upgraded = object.__new__(_adapter_type(type(buffer)))
    upgraded.__dict__.update(vars(buffer))
    upgraded._cached_capacity = capacity
    return upgraded


def install_fast_history_buffers(env) -> dict[str, int]:
    """Upgrade only this environment's observation and actuator delay buffers."""
    counts = {'observation': 0, 'actuator_delay': 0}
    for group in env.observation_manager._group_obs_term_history_buffer.values():
        for name, buffer in group.items():
            upgraded = upgrade_circular_buffer(buffer)
            counts['observation'] += int(upgraded is not buffer)
            group[name] = upgraded
    for articulation in env.scene.articulations.values():
        for actuator in articulation.actuators.values():
            for delay in vars(actuator).values():
                if hasattr(delay, '_circular_buffer'):
                    buffer = delay._circular_buffer
                    delay._circular_buffer = upgrade_circular_buffer(buffer)
                    counts['actuator_delay'] += int(delay._circular_buffer is not buffer)
    return counts
