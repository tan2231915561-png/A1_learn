"""Speed-agnostic AMP expert data, discriminator, and replay components."""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


STYLE_NAMES = (
    "unsupported",
    "stand",
    "forward_slow",
    "forward_medium",
    "forward_fast",
    "backward",
    "lateral_left",
    "lateral_right",
    "turn_left",
    "turn_right",
    "mixed_left",
    "mixed_right",
)
STYLE_TO_ID = {name: index for index, name in enumerate(STYLE_NAMES)}


class AMPStateNormalizer(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("std", std.detach().clone().clamp(min=1.0e-4))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return (state - self.mean) / self.std


def _motion_state(data) -> np.ndarray:
    joint_pos = np.asarray(data["joint_pos"], dtype=np.float32)
    base_lin_vel = np.asarray(data["base_lin_vel"], dtype=np.float32)
    base_ang_vel = np.asarray(data["base_ang_vel"], dtype=np.float32)
    joint_vel = np.asarray(data["joint_vel"], dtype=np.float32)
    base_height = np.asarray(data["root_height"], dtype=np.float32).reshape(joint_pos.shape[0], 1)
    expected_shapes = {
        "joint_pos": (joint_pos.shape[0], 12),
        "base_lin_vel": (joint_pos.shape[0], 3),
        "base_ang_vel": (joint_pos.shape[0], 3),
        "joint_vel": (joint_pos.shape[0], 12),
        "root_height": (joint_pos.shape[0], 1),
    }
    actual_shapes = {
        "joint_pos": joint_pos.shape,
        "base_lin_vel": base_lin_vel.shape,
        "base_ang_vel": base_ang_vel.shape,
        "joint_vel": joint_vel.shape,
        "root_height": base_height.shape,
    }
    if actual_shapes != expected_shapes:
        raise ValueError(f"AMP motion field shapes do not match reference 31D contract: {actual_shapes}")
    state = np.concatenate((joint_pos, base_lin_vel, base_ang_vel, joint_vel, base_height), axis=1)
    if state.shape[1] != 31 or not np.isfinite(state).all():
        raise ValueError(f"AMP motion state must be finite 31D, got {state.shape}")
    return state


class AMPExpertDataset:
    def __init__(self, manifest_path: str | Path, *, device: str | torch.device) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != "gogo_a1_pace_amp/v2":
            raise ValueError(f"unsupported AMP manifest schema: {manifest.get('schema')!r}")
        if int(manifest.get("amp_state_dim", 0)) != 31:
            raise ValueError("AMP manifest must declare amp_state_dim=31")
        self.device = torch.device(device)
        self.style_names = tuple(name for name in STYLE_NAMES[1:] if manifest["styles"].get(name))
        self.transitions: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        all_states = []
        for style_name in self.style_names:
            style_id = STYLE_TO_ID[style_name]
            states_for_style = []
            next_for_style = []
            for filename in manifest["styles"][style_name]:
                data = np.load(self.manifest_path.parent / filename)
                state = torch.as_tensor(_motion_state(data), device=self.device)
                if state.shape[0] < 2:
                    raise ValueError(f"AMP motion requires at least two frames: {filename}")
                states_for_style.append(state[:-1])
                next_for_style.append(state[1:])
                all_states.extend((state[:-1], state[1:]))
            self.transitions[style_id] = (torch.cat(states_for_style), torch.cat(next_for_style))
        if not self.transitions:
            raise ValueError("AMP dataset contains no transitions")
        stacked = torch.cat(all_states)
        self.state_dim = int(stacked.shape[1])
        self.normalizer = AMPStateNormalizer(stacked.mean(dim=0), stacked.std(dim=0, unbiased=False))

    def sample_matching(self, style_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        style_ids = style_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        states = torch.empty((style_ids.numel(), self.state_dim), device=self.device)
        next_states = torch.empty_like(states)
        for style_id in torch.unique(style_ids).tolist():
            if int(style_id) not in self.transitions:
                raise ValueError(f"AMP dataset has no expert transitions for style id {style_id}")
            mask = style_ids == int(style_id)
            source, source_next = self.transitions[int(style_id)]
            indices = torch.randint(0, source.shape[0], (int(mask.sum().item()),), device=self.device)
            states[mask] = source[indices]
            next_states[mask] = source_next[indices]
        return states, next_states


class AMPDiscriminator(nn.Module):
    def __init__(self, *, state_dim: int = 31, hidden_dims: tuple[int, ...] = (128, 64)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = int(state_dim) * 2
        for hidden in hidden_dims:
            layers.extend((nn.Linear(current, int(hidden)), nn.ELU()))
            current = int(hidden)
        layers.append(nn.Linear(current, 1))
        self.net = nn.Sequential(*layers)
        self.state_dim = int(state_dim)

    def logits(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        if state.shape != next_state.shape or state.shape[-1] != self.state_dim:
            raise ValueError(f"AMP discriminator expected matching {self.state_dim}D states")
        return self.net(torch.cat((state, next_state), dim=-1)).squeeze(-1)

    @torch.no_grad()
    def reward(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        normalizer: AMPStateNormalizer | None = None,
    ) -> torch.Tensor:
        if normalizer is not None:
            state = normalizer(state)
            next_state = normalizer(next_state)
        return F.softplus(self.logits(state, next_state)).clamp(max=5.0).detach()


class AMPReplayBuffer:
    def __init__(self, *, capacity: int, state_dim: int, device: str | torch.device) -> None:
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.device = torch.device(device)
        self.states = torch.zeros(self.capacity, self.state_dim, device=self.device)
        self.next_states = torch.zeros_like(self.states)
        self.styles = torch.zeros(self.capacity, dtype=torch.long, device=self.device)
        self.size = 0
        self.position = 0

    def __len__(self) -> int:
        return self.size

    def insert(self, state: torch.Tensor, next_state: torch.Tensor, style_ids: torch.Tensor) -> None:
        state = state.detach().to(self.device)
        next_state = next_state.detach().to(self.device)
        style_ids = style_ids.detach().to(self.device, dtype=torch.long).reshape(-1)
        if state.shape != next_state.shape or state.shape != (style_ids.numel(), self.state_dim):
            raise ValueError("AMP replay transition shapes do not match")
        for index in range(state.shape[0]):
            self.states[self.position].copy_(state[index])
            self.next_states[self.position].copy_(next_state[index])
            self.styles[self.position] = style_ids[index]
            self.position = (self.position + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.size == 0:
            raise ValueError("cannot sample an empty AMP replay buffer")
        count = min(int(batch_size), self.size)
        indices = torch.randperm(self.size, device=self.device)[:count]
        return self.states[indices], self.next_states[indices], self.styles[indices]

    def state_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "state_dim": self.state_dim,
            "size": self.size,
            "position": self.position,
            "states": self.states[: self.size].detach().cpu(),
            "next_states": self.next_states[: self.size].detach().cpu(),
            "styles": self.styles[: self.size].detach().cpu(),
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state["capacity"]) != self.capacity or int(state["state_dim"]) != self.state_dim:
            raise ValueError("AMP replay checkpoint contract mismatch")
        self.size = int(state["size"])
        self.position = int(state["position"])
        self.states[: self.size].copy_(state["states"].to(self.device))
        self.next_states[: self.size].copy_(state["next_states"].to(self.device))
        self.styles[: self.size].copy_(state["styles"].to(self.device))


def discriminator_step(
    discriminator: AMPDiscriminator,
    optimizer: torch.optim.Optimizer,
    normalizer: AMPStateNormalizer,
    *,
    policy_state: torch.Tensor,
    policy_next_state: torch.Tensor,
    style_ids: torch.Tensor,
    expert_dataset: AMPExpertDataset,
    gradient_penalty_coef: float = 10.0,
    instance_noise_std: float = 0.0,
) -> dict[str, float]:
    expert_state, expert_next = expert_dataset.sample_matching(style_ids)
    policy_state = normalizer(policy_state.detach())
    policy_next_state = normalizer(policy_next_state.detach())
    expert_state = normalizer(expert_state.detach()).requires_grad_(True)
    expert_next = normalizer(expert_next.detach()).requires_grad_(True)
    if instance_noise_std > 0.0:
        policy_state = policy_state + float(instance_noise_std) * torch.randn_like(policy_state)
        policy_next_state = policy_next_state + float(instance_noise_std) * torch.randn_like(policy_next_state)
        expert_state = expert_state + float(instance_noise_std) * torch.randn_like(expert_state)
        expert_next = expert_next + float(instance_noise_std) * torch.randn_like(expert_next)
    policy_logits = discriminator.logits(policy_state, policy_next_state)
    expert_logits = discriminator.logits(expert_state, expert_next)
    policy_target = torch.full_like(policy_logits, 0.2)
    expert_target = torch.full_like(expert_logits, 0.8)
    classification = F.binary_cross_entropy_with_logits(policy_logits, policy_target)
    classification += F.binary_cross_entropy_with_logits(expert_logits, expert_target)
    gradients = torch.autograd.grad(
        expert_logits.sum(),
        (expert_state, expert_next),
        create_graph=True,
    )
    grad_penalty = sum(torch.square(gradient).sum(dim=1).mean() for gradient in gradients)
    loss = classification + float(gradient_penalty_coef) * grad_penalty
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        policy_accuracy = (torch.sigmoid(policy_logits) < 0.5).float().mean()
        expert_accuracy = (torch.sigmoid(expert_logits) >= 0.5).float().mean()
    return {
        "disc_loss": float(loss.detach().item()),
        "disc_classification": float(classification.detach().item()),
        "disc_grad_penalty": float(grad_penalty.detach().item()),
        "disc_accuracy_policy": float(policy_accuracy.item()),
        "disc_accuracy_expert": float(expert_accuracy.item()),
    }


__all__ = [
    "AMPDiscriminator",
    "AMPExpertDataset",
    "AMPReplayBuffer",
    "AMPStateNormalizer",
    "STYLE_NAMES",
    "STYLE_TO_ID",
    "discriminator_step",
]
