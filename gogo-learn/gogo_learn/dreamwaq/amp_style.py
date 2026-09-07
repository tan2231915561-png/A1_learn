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
    """Reference-compatible running normalizer for AMP observations.

    ``mean`` and ``std`` are kept as buffers for compatibility with the older
    A1 checkpoints.  The additional ``count`` buffer records how much data has
    contributed to the running moments, matching the reference ``Normalizer``.
    """

    _DEFAULT_EPSILON = 1.0e-4
    _DEFAULT_COUNT = 1.0e-4

    def __init__(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        *,
        clip_obs: float = 10.0,
        count: float = _DEFAULT_COUNT,
        epsilon: float = _DEFAULT_EPSILON,
    ) -> None:
        super().__init__()
        if mean.ndim != 1 or std.shape != mean.shape:
            raise ValueError("AMP normalizer mean and std must be matching 1D tensors")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("AMP normalizer statistics must be finite")
        if float(count) <= 0.0 or not np.isfinite(float(count)):
            raise ValueError("AMP normalizer count must be finite and positive")
        if float(epsilon) <= 0.0 or not np.isfinite(float(epsilon)):
            raise ValueError("AMP normalizer epsilon must be finite and positive")
        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("std", std.detach().clone().clamp(min=1.0e-4))
        self.register_buffer(
            "count",
            torch.tensor(float(count), dtype=torch.float64, device=mean.device),
        )
        self.clip_obs = float(clip_obs)
        self.epsilon = float(epsilon)
        if self.clip_obs <= 0.0:
            raise ValueError("clip_obs must be positive")

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.shape[-1] != self.mean.numel():
            raise ValueError(
                f"AMP normalizer expected last dimension {self.mean.numel()}, got {state.shape[-1]}"
            )
        return torch.clamp((state - self.mean) / self.std, -self.clip_obs, self.clip_obs)

    @torch.no_grad()
    def update(self, states: torch.Tensor) -> None:
        """Merge a finite batch into the running moments."""

        if not isinstance(states, torch.Tensor):
            raise TypeError("AMP normalizer update expects a torch.Tensor")
        if states.ndim == 0 or states.shape[-1] != self.mean.numel():
            raise ValueError(
                f"AMP normalizer update expected [..., {self.mean.numel()}] states, got {tuple(states.shape)}"
            )
        batch = states.detach().to(device=self.mean.device, dtype=self.mean.dtype).reshape(-1, self.mean.numel())
        if batch.shape[0] == 0:
            raise ValueError("AMP normalizer update cannot consume an empty batch")
        if not bool(torch.isfinite(batch).all()):
            raise ValueError("AMP normalizer update batch must be finite")

        batch_count = float(batch.shape[0])
        batch_mean = batch.mean(dim=0)
        batch_var = batch.var(dim=0, unbiased=False)
        old_count = self.count
        batch_count_tensor = torch.tensor(batch_count, dtype=old_count.dtype, device=old_count.device)
        total_count = old_count + batch_count_tensor
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * (batch_count_tensor.to(self.mean.dtype) / total_count.to(self.mean.dtype))
        old_var = torch.square(self.std)
        second_moment = old_var * old_count.to(self.mean.dtype) + batch_var * batch_count_tensor.to(self.mean.dtype)
        second_moment = second_moment + torch.square(delta) * (
            old_count.to(self.mean.dtype)
            * batch_count_tensor.to(self.mean.dtype)
            / total_count.to(self.mean.dtype)
        )
        new_var = second_moment / total_count.to(self.mean.dtype)
        self.mean.copy_(new_mean)
        self.std.copy_(torch.sqrt(torch.clamp(new_var + self.epsilon, min=1.0e-8)).clamp(min=1.0e-4))
        self.count.copy_(total_count)

    @torch.no_grad()
    def reset_reference(self) -> None:
        """Reset to the reference implementation's zero/one initialization."""

        self.mean.zero_()
        self.std.fill_(1.0)
        self.count.fill_(self._DEFAULT_COUNT)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # Older A1 AMP checkpoints predate the running-count buffer.  Treat
        # their statistics as a tiny-count warm start instead of rejecting
        # the checkpoint outright.
        state = dict(state_dict)
        state.setdefault(
            "count",
            torch.tensor(self._DEFAULT_COUNT, dtype=self.count.dtype, device=self.count.device),
        )
        return super().load_state_dict(state, strict=strict, assign=assign)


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
        all_transition_states = []
        all_transition_next_states = []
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
                all_transition_states.append(state[:-1])
                all_transition_next_states.append(state[1:])
            self.transitions[style_id] = (torch.cat(states_for_style), torch.cat(next_for_style))
        if not self.transitions:
            raise ValueError("AMP dataset contains no transitions")
        stacked = torch.cat(all_states)
        self._all_states = torch.cat(all_transition_states)
        self._all_next_states = torch.cat(all_transition_next_states)
        self.state_dim = int(stacked.shape[1])
        # Match IsaacGym's Normalizer initialization.  Expert data is still
        # sampled randomly; its moments are incorporated during each update.
        self.normalizer = AMPStateNormalizer(
            torch.zeros(self.state_dim, device=self.device, dtype=stacked.dtype),
            torch.ones(self.state_dim, device=self.device, dtype=stacked.dtype),
        )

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

    def sample_random(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """按所有专家帧统一采样，不按命令风格门控。"""
        count = int(batch_size)
        if count <= 0:
            raise ValueError("batch_size must be positive")
        indices = torch.randint(0, self._all_states.shape[0], (count,), device=self.device)
        return self._all_states[indices], self._all_next_states[indices]


def amp_reward_from_logits(
    logits: torch.Tensor,
    *,
    amp_reward_coef: float = 0.5,
    time_step: float = 0.02,
) -> torch.Tensor:
    """参考 IsaacGym 的二次 AMP reward：`dt * coef * [1-(D-1)^2/4]_+`。"""
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if not torch.isfinite(logits).all():
        raise ValueError("AMP discriminator logits must be finite")
    if float(time_step) <= 0.0 or float(amp_reward_coef) < 0.0:
        raise ValueError("time_step must be positive and amp_reward_coef must be non-negative")
    return float(time_step) * float(amp_reward_coef) * torch.clamp(
        1.0 - 0.25 * torch.square(logits - 1.0), min=0.0
    )


def amp_discriminator_mse_loss(
    policy_logits: torch.Tensor,
    expert_logits: torch.Tensor,
) -> torch.Tensor:
    """参考实现的判别器目标：policy=-1，expert=+1。"""
    if policy_logits.shape != expert_logits.shape:
        raise ValueError("policy and expert logits must have the same shape")
    return 0.5 * (
        F.mse_loss(policy_logits, -torch.ones_like(policy_logits))
        + F.mse_loss(expert_logits, torch.ones_like(expert_logits))
    )


class AMPDiscriminator(nn.Module):
    def __init__(self, *, state_dim: int = 31, hidden_dims: tuple[int, ...] = (1024, 512)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = int(state_dim) * 2
        for hidden in hidden_dims:
            layers.extend((nn.Linear(current, int(hidden)), nn.LeakyReLU()))
            current = int(hidden)
        layers.append(nn.Linear(current, 1))
        self.net = nn.Sequential(*layers)
        self.state_dim = int(state_dim)
        self.input_dim = self.state_dim * 2

    def forward(self, transition: torch.Tensor) -> torch.Tensor:
        if transition.ndim == 0 or transition.shape[-1] != self.input_dim:
            raise ValueError(f"AMP discriminator expected {self.input_dim}D transitions")
        return self.net(transition)

    def logits(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        if state.shape != next_state.shape or state.shape[-1] != self.state_dim:
            raise ValueError(f"AMP discriminator expected matching {self.state_dim}D states")
        return self(torch.cat((state, next_state), dim=-1)).squeeze(-1)

    def compute_grad_pen(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        lambda_: float = 10.0,
    ) -> torch.Tensor:
        """参考实现的 transition 输入梯度惩罚。"""
        transition = torch.cat((state.detach(), next_state.detach()), dim=-1).requires_grad_(True)
        output = self(transition).squeeze(-1)
        gradient = torch.autograd.grad(output.sum(), transition, create_graph=True)[0]
        return float(lambda_) * torch.square(gradient.norm(2, dim=1)).mean()

    @torch.no_grad()
    def reward(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        normalizer: AMPStateNormalizer | None = None,
        *,
        amp_reward_coef: float = 0.5,
        time_step: float = 0.02,
    ) -> torch.Tensor:
        if normalizer is not None:
            state = normalizer(state)
            next_state = normalizer(next_state)
        return amp_reward_from_logits(
            self.logits(state, next_state),
            amp_reward_coef=amp_reward_coef,
            time_step=time_step,
        ).detach()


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

    def clear(self) -> None:
        self.size = 0
        self.position = 0

    def insert(self, state: torch.Tensor, next_state: torch.Tensor, style_ids: torch.Tensor) -> None:
        state = state.detach().to(self.device)
        next_state = next_state.detach().to(self.device)
        style_ids = style_ids.detach().to(self.device, dtype=torch.long).reshape(-1)
        if state.shape != next_state.shape or state.shape != (style_ids.numel(), self.state_dim):
            raise ValueError("AMP replay transition shapes do not match")
        if not torch.isfinite(state).all() or not torch.isfinite(next_state).all():
            raise ValueError("AMP replay transitions must be finite")
        count = int(state.shape[0])
        if count == 0:
            return
        # 保留最新 capacity 条，避免一次 rollout 大于环形缓冲区时产生越界。
        if count > self.capacity:
            state = state[-self.capacity :]
            next_state = next_state[-self.capacity :]
            style_ids = style_ids[-self.capacity :]
            count = self.capacity
        indices = (torch.arange(count, device=self.device) + self.position) % self.capacity
        self.states.index_copy_(0, indices, state)
        self.next_states.index_copy_(0, indices, next_state)
        self.styles.index_copy_(0, indices, style_ids)
        self.position = (self.position + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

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
        size = int(state["size"])
        position = int(state["position"])
        if not 0 <= size <= self.capacity or not 0 <= position < self.capacity:
            raise ValueError("AMP replay checkpoint cursor is out of range")
        if state["states"].shape != (size, self.state_dim) or state["next_states"].shape != (size, self.state_dim):
            raise ValueError("AMP replay checkpoint tensor shape mismatch")
        if state["styles"].shape != (size,):
            raise ValueError("AMP replay checkpoint style shape mismatch")
        self.size = size
        self.position = position
        self.states.zero_()
        self.next_states.zero_()
        self.styles.zero_()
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
    expert_state = normalizer(expert_state.detach())
    expert_next = normalizer(expert_next.detach())
    if instance_noise_std > 0.0:
        policy_state = policy_state + float(instance_noise_std) * torch.randn_like(policy_state)
        policy_next_state = policy_next_state + float(instance_noise_std) * torch.randn_like(policy_next_state)
        expert_state = expert_state + float(instance_noise_std) * torch.randn_like(expert_state)
        expert_next = expert_next + float(instance_noise_std) * torch.randn_like(expert_next)
    policy_logits = discriminator.logits(policy_state, policy_next_state)
    expert_transition = torch.cat((expert_state, expert_next), dim=-1).detach().requires_grad_(True)
    expert_logits = discriminator.net(expert_transition).squeeze(-1)
    classification = amp_discriminator_mse_loss(policy_logits, expert_logits)
    gradients = torch.autograd.grad(
        expert_logits.sum(),
        expert_transition,
        create_graph=True,
    )
    grad_penalty = torch.square(gradients[0].norm(2, dim=1)).mean()
    loss = classification + float(gradient_penalty_coef) * grad_penalty
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        policy_accuracy = (policy_logits < 0.0).float().mean()
        expert_accuracy = (expert_logits >= 0.0).float().mean()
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
    "amp_discriminator_mse_loss",
    "amp_reward_from_logits",
    "discriminator_step",
]
