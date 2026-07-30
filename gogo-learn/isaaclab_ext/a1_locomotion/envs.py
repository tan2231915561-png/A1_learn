from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv


class DreamWaQPositiveRewardEnv(ManagerBasedRLEnv):
    """ManagerBasedRLEnv with DreamWaQ/legged_gym-style non-negative step rewards."""

    def step(self, action: torch.Tensor):
        obs, rewards, terminated, truncated, extras = super().step(action)
        rewards.clamp_(min=0.0)
        return obs, rewards, terminated, truncated, extras
