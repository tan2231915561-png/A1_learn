"""Speed-agnostic AMP expert data, discriminator, and replay components."""

from __future__ import annotations

from pathlib import Path
import json
import os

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

    Store pure float64 moments. Epsilon belongs only in the normalization
    denominator, never in the variance merged into subsequent batches.
    """

    _DEFAULT_EPSILON = 1.0e-4
    _DEFAULT_COUNT = 1.0e-4
    _FORMAT_VERSION = 2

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
        if bool(torch.any(std < 0.0)):
            raise ValueError("AMP normalizer standard deviation must be non-negative")
        if float(count) <= 0.0 or not np.isfinite(float(count)):
            raise ValueError("AMP normalizer count must be finite and positive")
        if float(epsilon) <= 0.0 or not np.isfinite(float(epsilon)):
            raise ValueError("AMP normalizer epsilon must be finite and positive")
        self.register_buffer("mean", mean.detach().to(dtype=torch.float64).clone())
        self.register_buffer("var", std.detach().to(dtype=torch.float64).square())
        self.register_buffer("format_version", torch.tensor(self._FORMAT_VERSION, device=mean.device))
        self.register_buffer(
            "count",
            torch.tensor(float(count), dtype=torch.float64, device=mean.device),
        )
        self.clip_obs = float(clip_obs)
        self.epsilon = float(epsilon)
        if self.clip_obs <= 0.0:
            raise ValueError("clip_obs must be positive")

    @property
    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.epsilon)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.shape[-1] != self.mean.numel():
            raise ValueError(
                f"AMP normalizer expected last dimension {self.mean.numel()}, got {state.shape[-1]}"
            )
        mean = self.mean.to(dtype=state.dtype)
        std = self.std.to(dtype=state.dtype)
        return torch.clamp((state - mean) / std, -self.clip_obs, self.clip_obs)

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
        second_moment = self.var * old_count + batch_var * batch_count_tensor
        second_moment = second_moment + torch.square(delta) * (
            old_count.to(self.mean.dtype)
            * batch_count_tensor.to(self.mean.dtype)
            / total_count.to(self.mean.dtype)
        )
        new_var = second_moment / total_count.to(self.mean.dtype)
        self.mean.copy_(new_mean)
        self.var.copy_(new_var.clamp(min=0.0))
        self.count.copy_(total_count)

    @torch.no_grad()
    def reset_reference(self) -> None:
        """Reset to the reference implementation's zero/one initialization."""

        self.mean.zero_()
        self.var.fill_(1.0)
        self.count.fill_(self._DEFAULT_COUNT)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if "format_version" not in state_dict or "var" not in state_dict:
            raise ValueError(
                "AMP normalizer legacy statistics contain accumulated epsilon; reset the AMP branch "
                "with GOGO_AMP_RESET_DISCRIMINATOR=1 before resuming this checkpoint"
            )
        if int(state_dict["format_version"]) != self._FORMAT_VERSION:
            raise ValueError("AMP normalizer checkpoint version is not supported")
        variance = state_dict["var"]
        if not bool(torch.isfinite(variance).all()) or bool(torch.any(variance < 0.0)):
            raise ValueError("AMP normalizer checkpoint variance must be finite and non-negative")
        if not bool(torch.isfinite(state_dict["mean"]).all()):
            raise ValueError("AMP normalizer checkpoint mean must be finite")
        count = state_dict["count"]
        if count.numel() != 1 or not bool(torch.isfinite(count).all()) or float(count) <= 0.0:
            raise ValueError("AMP normalizer checkpoint count must be finite and positive")
        state = dict(state_dict)
        for key in ("mean", "var", "count"):
            state[key] = state[key].to(dtype=torch.float64)
        return super().load_state_dict(state, strict=strict, assign=assign)


def _motion_state(data) -> np.ndarray:
    if "amp_state" in data:
        state = np.asarray(data["amp_state"], dtype=np.float32)
        if state.ndim != 2 or state.shape[1] not in (31, 43):
            raise ValueError(f"saved AMP state must have shape (N, 31) or (N, 43), got {state.shape}")
        if state.shape[0] < 2 or not np.isfinite(state).all():
            raise ValueError("saved AMP state must contain at least two finite frames")
        # foot_pos_body may still be present for expert-reset validation, but
        # it is not part of the 31D discriminator state contract.
        return state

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


def _expert_frame_mask(state: np.ndarray) -> np.ndarray:
    """Return frames that are physically plausible for the 31D A1 AMP state.

    The filter is opt-in because the reference implementation does not impose
    these bounds.  It targets capture transients and isolated velocity spikes,
    while preserving the complete command/style pool.
    """

    if state.ndim != 2 or state.shape[1] != 31:
        raise ValueError(f"expert frame filtering expects [N, 31], got {state.shape}")
    valid = np.isfinite(state).all(axis=1)
    if not bool(os.environ.get("GOGO_AMP_FILTER_ABNORMAL_FRAMES", "0") in {"1", "true", "True", "yes", "Yes"}):
        return valid

    min_height = float(os.environ.get("GOGO_AMP_EXPERT_MIN_HEIGHT", "0.20"))
    max_joint_velocity = float(os.environ.get("GOGO_AMP_EXPERT_MAX_JOINT_VEL", "15.0"))
    max_lin_velocity = float(os.environ.get("GOGO_AMP_EXPERT_MAX_LIN_VEL", "3.0"))
    max_ang_velocity = float(os.environ.get("GOGO_AMP_EXPERT_MAX_ANG_VEL", "6.0"))
    if min_height < 0.0 or max_joint_velocity <= 0.0 or max_lin_velocity <= 0.0 or max_ang_velocity <= 0.0:
        raise ValueError("AMP expert frame filter thresholds must be positive")

    valid &= state[:, 30] >= min_height
    valid &= np.max(np.abs(state[:, 18:30]), axis=1) <= max_joint_velocity
    valid &= np.linalg.norm(state[:, 12:15], axis=1) <= max_lin_velocity
    valid &= np.linalg.norm(state[:, 15:18], axis=1) <= max_ang_velocity
    return valid


class AMPExpertDataset:
    def __init__(
        self,
        manifest_path: str | Path,
        *,
        device: str | torch.device,
        excluded_styles: set[str] | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        schema = manifest.get("schema")
        if schema not in {"gogo_a1_pace_amp/v2", "gogo_a1_pace_amp/v3", "gogo_a1_pace_amp/v4"}:
            raise ValueError(f"unsupported AMP manifest schema: {manifest.get('schema')!r}")
        if schema == "gogo_a1_pace_amp/v3" and manifest.get("amp_state_source") != "actual_robot_state":
            raise ValueError("v3 AMP manifest must declare amp_state_source=actual_robot_state")
        if int(manifest.get("amp_state_dim", 0)) not in (31, 43):
            raise ValueError("AMP manifest must declare amp_state_dim=31 or 43")
        self.device = torch.device(device)
        excluded_styles = set(excluded_styles or ())
        self.style_names = tuple(
            name for name in STYLE_NAMES[1:] if manifest["styles"].get(name) and name not in excluded_styles
        )
        self.transitions: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        all_states = []
        all_transition_states = []
        all_transition_next_states = []
        self.filtered_frame_count = 0
        self.total_frame_count = 0
        self.filtered_transition_count = 0
        self.total_transition_count = 0
        for style_name in self.style_names:
            style_id = STYLE_TO_ID[style_name]
            states_for_style = []
            next_for_style = []
            for filename in manifest["styles"][style_name]:
                data = np.load(self.manifest_path.parent / filename)
                state_np = _motion_state(data)
                valid_mask = _expert_frame_mask(state_np)
                self.total_frame_count += int(state_np.shape[0])
                self.filtered_frame_count += int((~valid_mask).sum())
                if int(valid_mask.sum()) < 3:
                    raise ValueError(f"AMP motion requires at least two frames: {filename}")
                state = torch.as_tensor(state_np, device=self.device)
                transition_mask = torch.as_tensor(
                    valid_mask[:-1] & valid_mask[1:], device=self.device, dtype=torch.bool
                )
                current = state[:-1][transition_mask]
                next_state = state[1:][transition_mask]
                if current.shape[0] == 0:
                    continue
                self.total_transition_count += int(state.shape[0] - 1)
                self.filtered_transition_count += int((~transition_mask).sum().item())
                states_for_style.append(current)
                next_for_style.append(next_state)
                all_states.extend((current, next_state))
                all_transition_states.append(current)
                all_transition_next_states.append(next_state)
            if not states_for_style:
                raise ValueError(f"AMP style has no valid transitions after filtering: {style_name}")
            self.transitions[style_id] = (torch.cat(states_for_style), torch.cat(next_for_style))
        if not self.transitions:
            raise ValueError("AMP dataset contains no transitions")
        stacked = torch.cat(all_states)
        self._all_states = torch.cat(all_transition_states)
        self._all_next_states = torch.cat(all_transition_next_states)
        # Pre-build flat interpolation pool with valid (non-boundary) start indices
        seen_files = set()
        all_frames = []
        valid_starts = []
        offset = 0
        for style_name in self.style_names:
            for filename in manifest["styles"][style_name]:
                if filename in seen_files:
                    continue
                seen_files.add(filename)
                data = np.load(self.manifest_path.parent / filename)
                state_np = _motion_state(data)
                valid_mask = _expert_frame_mask(state_np)
                state = torch.as_tensor(state_np, device=self.device)
                if state.shape[0] >= 3:
                    all_frames.append(state)
                    valid = torch.as_tensor(valid_mask, device=self.device, dtype=torch.bool)
                    n = state.shape[0]
                    starts = torch.arange(offset, offset + n - 2, device=self.device)
                    starts = starts[valid[:-2] & valid[1:-1] & valid[2:]]
                    valid_starts.append(starts)
                    offset += n
        if all_frames:
            self._interp_all = torch.cat(all_frames, dim=0)
            self._interp_valid_starts = torch.cat(valid_starts, dim=0)
        else:
            self._interp_all = torch.cat([self._all_states, self._all_next_states[-1:]])
            self._interp_valid_starts = torch.arange(0, self._interp_all.shape[0] - 2, device=self.device)
        self.state_dim = int(stacked.shape[1])
        if os.environ.get("GOGO_AMP_FILTER_ABNORMAL_FRAMES", "0") in {"1", "true", "True", "yes", "Yes"}:
            print(
                "[INFO] AMP expert frame filter: "
                f"removed {self.filtered_frame_count}/{self.total_frame_count} frames and "
                f"{self.filtered_transition_count}/{self.total_transition_count} transitions; "
                f"valid interpolation starts={self._interp_valid_starts.numel()}",
                flush=True,
            )
        # Match IsaacGym's Normalizer initialization.  Expert data is still
        # sampled randomly; its moments are incorporated during each update.
        self.normalizer = AMPStateNormalizer(
            torch.zeros(self.state_dim, device=self.device, dtype=stacked.dtype),
            torch.ones(self.state_dim, device=self.device, dtype=stacked.dtype),
        )

    def sample_matching(self, style_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Random sampling (no style matching) - all expert data is one pool."""
        return self.sample_random(style_ids.numel())

    def _sample_interpolated_batch(self, seq_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample transitions at random continuous time points with linear interpolation."""
        count = int(seq_indices.numel())
        if count <= 0:
            raise ValueError("batch_size must be positive")
        idx = self._interp_valid_starts[
            torch.randint(0, self._interp_valid_starts.shape[0], (count,), device=self.device)
        ]
        alpha = torch.rand(count, 1, device=self.device)
        s0 = self._interp_all[idx]
        s1 = self._interp_all[idx + 1]
        s2 = self._interp_all[idx + 2]
        current = s0 * (1 - alpha) + s1 * alpha
        next_state = s1 * (1 - alpha) + s2 * alpha
        return current, next_state

    def sample_random(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized interpolated random sampling with no cross-file transitions."""
        count = int(batch_size)
        if count <= 0:
            raise ValueError("batch_size must be positive")
        idx = self._interp_valid_starts[torch.randint(0, self._interp_valid_starts.shape[0], (count,), device=self.device)]
        alpha = torch.rand(count, 1, device=self.device)
        s0 = self._interp_all[idx]
        s1 = self._interp_all[idx + 1]
        s2 = self._interp_all[idx + 2]
        states = s0 * (1 - alpha) + s1 * alpha
        next_states = s1 * (1 - alpha) + s2 * alpha
        return states, next_states


def amp_reward_from_logits(
    logits: torch.Tensor,
    *,
    amp_reward_coef: float = 0.5,
    time_step: float = 1.0,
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


def discriminator_step(
    discriminator: "AMPDiscriminator",
    optimizer: torch.optim.Optimizer,
    normalizer: AMPStateNormalizer,
    *,
    policy_state: torch.Tensor,
    policy_next_state: torch.Tensor,
    style_ids: torch.Tensor,
    expert_dataset: AMPExpertDataset,
    gradient_penalty_coef: float = 0.0,
) -> dict[str, float]:
    """Run one standalone discriminator update for tests and diagnostics.

    The policy transition is detached before it enters this helper.  This
    keeps the discriminator update independent from PPO/CENet gradients while
    retaining the same 31D state contract as the integrated AMP runner.
    """

    if policy_state.shape != policy_next_state.shape:
        raise ValueError("policy transition states must have matching shapes")
    if policy_state.ndim != 2 or policy_state.shape[-1] != normalizer.mean.numel():
        raise ValueError("policy transition shape does not match the AMP normalizer")
    if style_ids.ndim != 1 or style_ids.shape[0] != policy_state.shape[0]:
        raise ValueError("style_ids must contain one style per policy transition")
    if float(gradient_penalty_coef) < 0.0 or not np.isfinite(float(gradient_penalty_coef)):
        raise ValueError("gradient_penalty_coef must be finite and non-negative")

    policy_state = policy_state.detach()
    policy_next_state = policy_next_state.detach()
    expert_state, expert_next_state = expert_dataset.sample_matching(style_ids.detach())
    normalizer.update(torch.cat((policy_state, policy_next_state, expert_state, expert_next_state), dim=0))
    policy_state_n = normalizer(policy_state)
    policy_next_state_n = normalizer(policy_next_state)
    expert_state_n = normalizer(expert_state)
    expert_next_state_n = normalizer(expert_next_state)

    policy_logits = discriminator.logits(policy_state_n, policy_next_state_n)
    expert_logits = discriminator.logits(expert_state_n, expert_next_state_n)
    loss = amp_discriminator_mse_loss(policy_logits, expert_logits)
    gradient_penalty = torch.zeros((), device=loss.device, dtype=loss.dtype)
    if gradient_penalty_coef > 0.0:
        alpha = torch.rand(policy_state_n.shape[0], 1, device=policy_state_n.device)
        interp_state = (alpha * policy_state_n + (1.0 - alpha) * expert_state_n).detach().requires_grad_(True)
        interp_next = (alpha * policy_next_state_n + (1.0 - alpha) * expert_next_state_n).detach().requires_grad_(True)
        interp_logits = discriminator.logits(interp_state, interp_next)
        grad_state, grad_next = torch.autograd.grad(
            interp_logits.sum(), (interp_state, interp_next), create_graph=True
        )
        gradient_penalty = (grad_state.square().sum(dim=-1) + grad_next.square().sum(dim=-1)).mean()
        loss = loss + float(gradient_penalty_coef) * gradient_penalty

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        policy_accuracy = (policy_logits < 0.0).float().mean()
        expert_accuracy = (expert_logits > 0.0).float().mean()
    return {
        "disc_loss": float(loss.detach().item()),
        "disc_policy_accuracy": float(policy_accuracy.item()),
        "disc_expert_accuracy": float(expert_accuracy.item()),
        # Backward-compatible names used by the standalone AMP diagnostics.
        "disc_accuracy_policy": float(policy_accuracy.item()),
        "disc_accuracy_expert": float(expert_accuracy.item()),
        "gradient_penalty": float(gradient_penalty.detach().item()),
    }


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
        time_step: float = 1.0,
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












