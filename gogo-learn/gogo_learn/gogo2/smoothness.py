"""Per-episode finite differences of the targets actually sent to the actuator."""
import torch


class TargetSecondDifference:
    def __init__(self, num_envs, num_joints, device, scale):
        self.scale = scale
        self.previous = torch.zeros(num_envs, num_joints, device=device)
        self.previous_previous = torch.zeros_like(self.previous)
        self.samples = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.samples[ids] = 0
        self.previous[ids] = 0
        self.previous_previous[ids] = 0

    def compute(self, target):
        difference = (target - 2 * self.previous + self.previous_previous) / self.scale
        penalty = difference.square().sum(dim=-1)
        penalty = torch.where(self.samples >= 2, penalty, torch.zeros_like(penalty))
        self.previous_previous.copy_(self.previous)
        self.previous.copy_(target)
        self.samples.add_(1).clamp_(max=2)
        return penalty
