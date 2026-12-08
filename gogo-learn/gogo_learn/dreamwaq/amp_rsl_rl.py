"""按参考 IsaacGym 语义接入 DreamWaQ+AMP。"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any

import torch

from .amp_contract import AMP_STATE_DIM, replace_terminal_next_state
from .amp_style import (
    AMPDiscriminator,
    AMPExpertDataset,
    AMPReplayBuffer,
    AMPStateNormalizer,
    amp_discriminator_mse_loss,
)
from .rsl_rl import DreamWaQPPO
from gogo_learn.dreamwaq.amp_style import STYLE_NAMES as _AMP_STYLE_NAMES
from .runner import DreamWaQOnPolicyRunner


AMP_FEATURE_ABLATIONS = {
    "full": (),
    "no_base_lin_vel": ("base_lin_vel",),
    "no_base_ang_vel": ("base_ang_vel",),
    "no_base_height": ("base_height",),
}

def _amp_field_slices(state_dim: int) -> dict:
    if state_dim == 31:
        return {"joint_pos": (0,12), "base_lin_vel": (12,15), "base_ang_vel": (15,18), "joint_vel": (18,30), "base_height": (30,31)}
    if state_dim == 43:
        return {"joint_pos": (0,12), "foot_pos": (12,24), "base_lin_vel": (24,27), "base_ang_vel": (27,30), "joint_vel": (30,42), "base_height": (42,43)}
    raise ValueError(f"unsupported AMP state dim: {state_dim}")


def terrain_amp_weight(
    terrain_levels: torch.Tensor,
    *,
    max_level: int,
    base_weight: float = 0.5,
    min_weight: float = 0.05,
) -> torch.Tensor:
    """Return per-environment AMP coefficients that decrease with terrain difficulty."""
    if max_level <= 1:
        return torch.full_like(terrain_levels, float(min_weight), dtype=torch.float32)
    fraction = terrain_levels.to(dtype=torch.float32).clamp(0, max_level - 1) / float(max_level - 1)
    return float(base_weight) - (float(base_weight) - float(min_weight)) * fraction


def apply_amp_feature_ablation(state: torch.Tensor, mode: str) -> torch.Tensor:
    """Zero selected AMP fields while preserving the state dimension contract."""
    if mode not in AMP_FEATURE_ABLATIONS:
        raise ValueError(f"unknown AMP feature ablation: {mode!r}")
    if mode == "full" or not AMP_FEATURE_ABLATIONS[mode]:
        return state.clone()
    fields = _amp_field_slices(state.shape[-1])
    masked = state.clone()
    for field_name in AMP_FEATURE_ABLATIONS[mode]:
        start, end = fields[field_name]
        masked[..., start:end] = 0.0
    return masked
def amp_weight_schedule(update_count: int, *, maximum: float) -> float:
    """保留旧接口；Reference AMP 使用固定 ``amp_reward_coef``，不使用门控日程。"""
    del update_count
    return float(maximum)


def combine_task_and_amp_reward(task_reward: torch.Tensor, amp_reward: torch.Tensor) -> torch.Tensor:
    """Combine task and AMP rewards using the reference additive contract."""

    if task_reward.shape != amp_reward.shape:
        raise ValueError(
            "task_reward and amp_reward must have identical shapes, "
            f"got {tuple(task_reward.shape)} and {tuple(amp_reward.shape)}"
        )
    return task_reward + amp_reward


def gaussian_kl_divergence(
    current_mean: torch.Tensor,
    current_std: torch.Tensor,
    anchor_mean: torch.Tensor,
    anchor_std: torch.Tensor,
) -> torch.Tensor:
    """兼容旧实验的高斯 KL 工具；Reference AMP 主路径不调用它。"""
    current_std = current_std.clamp(min=1.0e-5)
    anchor_std = anchor_std.clamp(min=1.0e-5)
    return torch.sum(
        torch.log(anchor_std / current_std)
        + (torch.square(current_std) + torch.square(current_mean - anchor_mean))
        / (2.0 * torch.square(anchor_std))
        - 0.5,
        dim=-1,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DreamWaQAMPPPO(DreamWaQPPO):
    """DreamWaQ PPO 与参考 AMP 判别器的联合更新。

    Actor/Critic/判别器共用 RL optimizer；CENet 仍由独立的
    ``cenet_optimizer`` 更新。这与参考 IsaacGym 的 ``PPO_DreamWaQ_AMP``
    参数所有权一致，同时保留当前工程对 CENet 梯度隔离的数值保护。
    """

    def __init__(
        self,
        *args: Any,
        amp_manifest_path: str,
        amp_enabled: bool = True,
        amp_reward_coef: float = 0.5,
        amp_discriminator_hidden_dims: tuple[int, ...] | list[int] = (1024, 512),
        amp_discriminator_lr: float | None = None,
        amp_replay_buffer_size: int = 1_000_000,
        amp_batch_size: int = 256,
        amp_gradient_penalty_coef: float = 10.0,
        amp_instance_noise_std: float = 0.0,
        amp_time_step: float = 0.02,
        amp_task_reward_lerp: float = 0.3,
        amp_reward_mode: str = "lerp",
        amp_task_reward_weight: float = 1.0,
        amp_style_reward_weight: float = 1.0,
        **kwargs: Any,
    ) -> None:
        # 兼容旧配置中已经删除的门控/anchor 参数，但不再让它们改变训练。
        for deprecated in (
            "amp_max_weight",
            "amp_anchor_kl_coef",
            "amp_discriminator_updates",
        ):
            kwargs.pop(deprecated, None)
        super().__init__(*args, **kwargs)

        self.amp_enabled = bool(amp_enabled)
        self.amp_manifest_path = Path(amp_manifest_path).resolve()
        if self.amp_enabled and not self.amp_manifest_path.is_file():
            raise ValueError(f"AMP manifest does not exist: {self.amp_manifest_path}")
        self.amp_manifest_sha256 = _sha256(self.amp_manifest_path) if self.amp_enabled else None
        self.amp_reward_coef = float(amp_reward_coef)
        self.amp_min_reward_coef = float(os.environ.get("GOGO_AMP_MIN_REWARD_COEF", "0.02"))
        self.amp_max_terrain_level = int(os.environ.get("GOGO_AMP_MAX_TERRAIN_LEVEL", "10"))
        self.amp_feature_ablation = os.environ.get("GOGO_AMP_FEATURE_ABLATION", "full")
        if self.amp_feature_ablation not in AMP_FEATURE_ABLATIONS:
            raise ValueError(f"unknown GOGO_AMP_FEATURE_ABLATION: {self.amp_feature_ablation!r}")
        self.amp_time_step = float(amp_time_step)
        self.amp_task_reward_lerp = float(amp_task_reward_lerp)
        self.amp_reward_mode = str(amp_reward_mode).strip().lower()
        self.amp_task_reward_weight = float(amp_task_reward_weight)
        self.amp_style_reward_weight = float(amp_style_reward_weight)
        if any(not math.isfinite(weight) or weight < 0.0 for weight in
               (self.amp_task_reward_weight, self.amp_style_reward_weight)):
            raise ValueError("AMP reward weights must be finite and non-negative")
        if self.amp_reward_mode not in {"lerp", "additive", "weighted"}:
            raise ValueError(
                f"amp_reward_mode must be 'lerp', 'additive' or 'weighted', got {amp_reward_mode!r}"
            )
        if (
            self.amp_reward_coef < 0.0
            or not 0.0 <= self.amp_min_reward_coef <= self.amp_reward_coef
            or self.amp_time_step <= 0.0
        ):
            raise ValueError("amp_reward_coef must be non-negative and amp_time_step must be positive")

        excluded_styles = {"stand"} if os.environ.get("GOGO_AMP_EXCLUDE_STAND", "0") == "1" else set()
        self.amp_dataset = AMPExpertDataset(
            self.amp_manifest_path,
            device=self.device,
            excluded_styles=excluded_styles,
        ) if self.amp_enabled else None
        if self.amp_dataset is not None and self.amp_dataset.state_dim != AMP_STATE_DIM:
            raise ValueError(
                f"AMP dataset state width {self.amp_dataset.state_dim} does not match {AMP_STATE_DIM}"
            )
        self.amp_normalizer: AMPStateNormalizer = (
            self.amp_dataset.normalizer if self.amp_dataset is not None
            else AMPStateNormalizer(torch.zeros(AMP_STATE_DIM), torch.ones(AMP_STATE_DIM))
        ).to(self.device)
        self.amp_discriminator = AMPDiscriminator(
            state_dim=AMP_STATE_DIM,
            hidden_dims=tuple(amp_discriminator_hidden_dims),
        ).to(self.device)
        # Keep the same optimizer groups/checkpoint layout, while Adam skips
        # frozen parameters entirely (including weight decay and moments).
        self.amp_discriminator.requires_grad_(self.amp_enabled)

        # Use one Adam for actor/critic/std/discriminator, but keep discriminator
        # parameters out of the PPO gradient-clipping ownership list. The
        # discriminator remains an optimizer group, while PPO clipping applies
        # only to policy/value/std parameters as in the reference implementation.
        if amp_discriminator_lr is not None and abs(float(amp_discriminator_lr) - float(self.learning_rate)) > 1.0e-12:
            raise ValueError("Reference AMP requires discriminator and PPO to share one learning rate")
        rl_parameters = list(self._rl_parameters)
        discriminator_layers = list(self.amp_discriminator.net.children())
        trunk_parameters = [parameter for layer in discriminator_layers[:-1] for parameter in layer.parameters()]
        head_parameters = list(discriminator_layers[-1].parameters())
        self.optimizer = torch.optim.Adam(
            [
                {"params": rl_parameters, "name": "actor_critic"},
                {"params": trunk_parameters, "weight_decay": 1.0e-4, "name": "amp_trunk"},
                {"params": head_parameters, "weight_decay": 1.0e-2, "name": "amp_head"},
            ],
            lr=self.learning_rate,
        )

        self.amp_replay = AMPReplayBuffer(
            capacity=int(amp_replay_buffer_size),
            state_dim=AMP_STATE_DIM,
            device=self.device,
        ) if self.amp_enabled else None
        self.amp_batch_size = int(amp_batch_size)
        if self.amp_batch_size <= 0:
            raise ValueError("amp_batch_size must be positive")
        self.amp_gradient_penalty_coef = float(amp_gradient_penalty_coef)
        self.amp_instance_noise_std = float(amp_instance_noise_std)
        self.amp_update_count = 0
        self._amp_current_state: torch.Tensor | None = None
        self._amp_last_reward = 0.0
        self._amp_last_reward_std = 0.0
        self._amp_last_discriminator_loss = 0.0
        self._amp_last_discriminator_classification = 0.0
        self._amp_last_discriminator_grad_penalty = 0.0
        self._amp_metric_sums = {
            "classification": 0.0,
            "grad_penalty": 0.0,
            "policy_mean": 0.0,
            "expert_mean": 0.0,
            "policy_accuracy": 0.0,
            "expert_accuracy": 0.0,
            "accuracy": 0.0,
            "policy_logit_std": 0.0,
            "expert_logit_std": 0.0,
        }
        self._amp_metric_count = 0
        self._amp_rollout_moments: torch.Tensor | None = None
        self._amp_rollout_steps = 0
        self._amp_command_steps = 0
        self._amp_current_command: torch.Tensor | None = None
        self._amp_height_target = 0.314

    def act(self, obs):
        if not self.amp_enabled:
            return super().act(obs)
        state = obs["amp_state"].detach()
        if state.shape[-1] != AMP_STATE_DIM:
            raise ValueError(f"environment AMP state must be {AMP_STATE_DIM}D, got {tuple(state.shape)}")
        if not bool(torch.isfinite(state).all()):
            raise FloatingPointError("environment AMP state contains NaN/Inf")
        self._amp_current_state = state
        base_env = getattr(getattr(self, "env", None), "unwrapped", None)
        command_manager = getattr(base_env, "command_manager", None)
        self._amp_current_command = (
            command_manager.get_command("base_velocity").detach().clone()
            if command_manager is not None else None
        )
        return super().act(obs)

    def _terminal_corrected_next_state(self, obs, dones, extras) -> torch.Tensor:
        if self._amp_current_state is None:
            raise RuntimeError("AMP act() must be called before process_env_step()")
        next_state = obs["amp_state"].detach()
        done_mask = dones.reshape(-1).to(dtype=torch.bool, device=next_state.device)
        terminal_state = extras.get("amp_terminal_state") if extras is not None else None
        terminal_mask = extras.get("amp_terminal_mask") if extras is not None else None
        if terminal_state is None or terminal_mask is None:
            if bool(done_mask.any()):
                raise RuntimeError("AMP environment did not provide pre-reset terminal state for a done transition")
            return next_state
        terminal_state = terminal_state.to(device=next_state.device, dtype=next_state.dtype)
        terminal_mask = terminal_mask.to(device=next_state.device, dtype=torch.bool).reshape(-1)
        if bool(torch.any(done_mask & ~terminal_mask)):
            raise RuntimeError("AMP terminal buffer is missing at least one terminated environment")
        return replace_terminal_next_state(next_state, terminal_state, done_mask)

    def process_env_step(self, obs, rewards, dones, extras):
        """Apply the configured AMP reward contract to one environment step."""
        if not self.amp_enabled:
            return super().process_env_step(obs, rewards, dones, extras)
        if self._amp_current_state is None:
            raise RuntimeError("AMP act() must be called before process_env_step()")
        next_state = self._terminal_corrected_next_state(obs, dones, extras)

        disc_reward = self.amp_discriminator.reward(
            apply_amp_feature_ablation(self._amp_current_state, self.amp_feature_ablation),
            apply_amp_feature_ablation(next_state, self.amp_feature_ablation),
            self.amp_normalizer,
            amp_reward_coef=self.amp_reward_coef,
            time_step=self.amp_time_step,
        )

        task_reward = rewards.detach().clone().reshape(disc_reward.shape)
        task_weight, style_weight = self._amp_reward_weights()
        final_reward = task_weight * task_reward + style_weight * disc_reward
        reported_lambda = task_weight
        if not bool(torch.isfinite(final_reward).all()):
            raise FloatingPointError("combined AMP reward contains NaN/Inf")
        self._amp_last_reward = float(disc_reward.mean().item())
        self._amp_last_reward_std = float(disc_reward.std(unbiased=False).item())
        self._amp_last_lambda = reported_lambda
        self._amp_last_lambda_min = reported_lambda
        self._amp_last_lambda_max = reported_lambda
        self._record_amp_rollout_metrics(next_state, task_reward, disc_reward, final_reward)

        # Reference stores ALL transitions, no command or terrain gating.
        self.amp_replay.insert(
            apply_amp_feature_ablation(self._amp_current_state, self.amp_feature_ablation),
            apply_amp_feature_ablation(next_state, self.amp_feature_ablation),
            torch.zeros(self._amp_current_state.shape[0], dtype=torch.long, device=self.device),
        )

        corrected_obs = obs.clone()
        corrected_obs["amp_state"] = next_state
        super().process_env_step(corrected_obs, final_reward, dones, extras)

    def _amp_reward_weights(self) -> tuple[float, float]:
        if self.amp_reward_mode == "weighted":
            return self.amp_task_reward_weight, self.amp_style_reward_weight
        if self.amp_reward_mode == "lerp":
            return self.amp_task_reward_lerp, 1.0 - self.amp_task_reward_lerp
        return 1.0, 1.0

    @torch.no_grad()
    def _record_amp_rollout_metrics(self, state, task_reward, disc_reward, final_reward) -> None:
        task_weight, style_weight = self._amp_reward_weights()
        task, style = task_weight * task_reward, style_weight * disc_reward
        height = state[:, 30]
        command = getattr(self, "_amp_current_command", None)
        lateral = state[:, 13] - command[:, 1] if command is not None else torch.zeros_like(height)
        values = torch.stack(
            (task, task.square(), style, style.square(), final_reward, final_reward.square(),
             height, height.square(), (height - getattr(self, "_amp_height_target", 0.314)).square(),
             state[:, 14].square(), lateral.square()), dim=-1,
        ).mean(dim=0)
        previous = getattr(self, "_amp_rollout_moments", None)
        self._amp_rollout_moments = values if previous is None else previous + values
        self._amp_rollout_steps = getattr(self, "_amp_rollout_steps", 0) + 1
        self._amp_command_steps = getattr(self, "_amp_command_steps", 0) + int(command is not None)

    @torch.no_grad()
    def _take_amp_rollout_metrics(self) -> dict[str, float]:
        metrics = {}
        moments = getattr(self, "_amp_rollout_moments", None)
        if moments is not None:
            values = (moments / self._amp_rollout_steps).cpu().tolist()
            for name, index in (("task_reward_weighted", 0), ("style_reward_weighted", 2), ("final_reward", 4)):
                metrics[f"Metrics/AMP/{name}_mean"] = values[index]
                metrics[f"Metrics/AMP/{name}_std"] = math.sqrt(max(values[index + 1] - values[index] ** 2, 0.0))
            metrics["Metrics/AMP/policy_height_mean"] = values[6]
            metrics["Metrics/AMP/policy_height_std"] = math.sqrt(max(values[7] - values[6] ** 2, 0.0))
            metrics["Metrics/AMP/height_error_rms"] = math.sqrt(max(values[8], 0.0))
            metrics["Metrics/AMP/vertical_velocity_rms"] = math.sqrt(max(values[9], 0.0))
            if self._amp_command_steps:
                metrics["Metrics/AMP/lateral_velocity_error_rms"] = math.sqrt(
                    max(values[10] * self._amp_rollout_steps / self._amp_command_steps, 0.0)
                )
        self._amp_rollout_moments = None
        self._amp_rollout_steps = self._amp_command_steps = 0
        std = self.amp_normalizer.std
        statistics = torch.stack((std[:12].mean(), std[12:15].mean(), std[15:18].mean(), std[18:30].mean(), std[30]))
        for name, value in zip(("joint_pos", "base_lin_vel", "base_ang_vel", "joint_vel", "base_height"), statistics.cpu().tolist()):
            metrics[f"Metrics/AMP/normalizer_std_{name}"] = value
        return metrics

    def _amp_training_loss(
        self,
        policy_state: torch.Tensor,
        policy_next_state: torch.Tensor,
        style_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ablation_mode = getattr(self, "amp_feature_ablation", "full")
        policy_state = apply_amp_feature_ablation(policy_state.detach(), ablation_mode)
        policy_next_state = apply_amp_feature_ablation(policy_next_state.detach(), ablation_mode)
        if style_ids is not None:
            valid_mask = style_ids > 0
            n_valid = int(valid_mask.sum().item())
            n_total = policy_state.shape[0]
            if n_valid == n_total:
                expert_state, expert_next_state = self.amp_dataset.sample_matching(style_ids)
            elif n_valid == 0:
                expert_state, expert_next_state = self.amp_dataset.sample_random(n_total)
            else:
                valid_ids = style_ids[valid_mask]
                expert_valid_s, expert_valid_sn = self.amp_dataset.sample_matching(valid_ids)
                expert_rand_s, expert_rand_sn = self.amp_dataset.sample_random(n_total - n_valid)
                expert_state = torch.empty_like(policy_state)
                expert_next_state = torch.empty_like(policy_next_state)
                expert_state[valid_mask] = expert_valid_s
                expert_next_state[valid_mask] = expert_valid_sn
                expert_state[~valid_mask] = expert_rand_s
                expert_next_state[~valid_mask] = expert_rand_sn
        else:
            expert_state, expert_next_state = self.amp_dataset.sample_random(policy_state.shape[0])
        expert_state = apply_amp_feature_ablation(expert_state, ablation_mode)
        expert_next_state = apply_amp_feature_ablation(expert_next_state, ablation_mode)
        policy_state_n = self.amp_normalizer(policy_state)
        policy_next_n = self.amp_normalizer(policy_next_state)
        expert_state_n = self.amp_normalizer(expert_state)
        expert_next_n = self.amp_normalizer(expert_next_state)
        if self.amp_instance_noise_std > 0.0:
            noise = float(self.amp_instance_noise_std)
            policy_state_n = policy_state_n + noise * torch.randn_like(policy_state_n)
            policy_next_n = policy_next_n + noise * torch.randn_like(policy_next_n)
            expert_state_n = expert_state_n + noise * torch.randn_like(expert_state_n)
            expert_next_n = expert_next_n + noise * torch.randn_like(expert_next_n)

        policy_logits = self.amp_discriminator.logits(policy_state_n, policy_next_n)
        expert_transition = torch.cat((expert_state_n, expert_next_n), dim=-1).detach().requires_grad_(True)
        expert_logits = self.amp_discriminator.net(expert_transition).squeeze(-1)
        classification = amp_discriminator_mse_loss(policy_logits, expert_logits)
        gradient = torch.autograd.grad(expert_logits.sum(), expert_transition, create_graph=True)[0]
        grad_penalty = torch.square(gradient.norm(2, dim=1)).mean()
        loss = classification + self.amp_gradient_penalty_coef * grad_penalty
        with torch.no_grad():
            policy_accuracy = (policy_logits < 0.0).to(dtype=torch.float32).mean()
            expert_accuracy = (expert_logits >= 0.0).to(dtype=torch.float32).mean()
            overall_accuracy = 0.5 * (policy_accuracy + expert_accuracy)
            policy_logit_std = policy_logits.std(unbiased=False)
            expert_logit_std = expert_logits.std(unbiased=False)
        metrics = {
            "amp_discriminator": float(loss.detach().item()),
            "amp_discriminator_classification": float(classification.detach().item()),
            "amp_discriminator_grad_penalty": float(grad_penalty.detach().item()),
            "amp_discriminator_policy_mean": float(policy_logits.detach().mean().item()),
            "amp_discriminator_expert_mean": float(expert_logits.detach().mean().item()),
            "amp_discriminator_policy_accuracy": float(policy_accuracy.item()),
            "amp_discriminator_expert_accuracy": float(expert_accuracy.item()),
            "amp_discriminator_accuracy": float(overall_accuracy.item()),
            "amp_discriminator_policy_logit_std": float(policy_logit_std.item()),
            "amp_discriminator_expert_logit_std": float(expert_logit_std.item()),
        }
        # Reference updates running statistics with the current policy and
        # expert states after each discriminator minibatch.  The next-state
        # tensors remain part of the discriminator input but are not added a
        # second time to the reference normalizer stream.
        self.amp_normalizer.update(policy_state)
        self.amp_normalizer.update(expert_state)
        return loss, metrics

    def extra_policy_losses(
        self,
        *,
        obs_batch,
        next_obs_batch,
        current_mean: torch.Tensor,
        current_std: torch.Tensor,
        privileged_velocity: torch.Tensor | None,
        use_estimator_mask: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        if not self.amp_enabled:
            return {}
        del current_mean, current_std, privileged_velocity, use_estimator_mask
        replay_style_ids = None
        if len(self.amp_replay) >= min(self.amp_batch_size, 1):
            policy_state, policy_next_state, replay_style_ids = self.amp_replay.sample(self.amp_batch_size)
        else:
            policy_state = obs_batch["amp_state"]
            policy_next_state = next_obs_batch["amp_state"]
        loss, metrics = self._amp_training_loss(policy_state, policy_next_state, style_ids=replay_style_ids)
        self._amp_last_discriminator_loss = metrics["amp_discriminator"]
        self._amp_last_discriminator_classification = metrics["amp_discriminator_classification"]
        self._amp_last_discriminator_grad_penalty = metrics["amp_discriminator_grad_penalty"]
        self._amp_metric_sums["classification"] += metrics["amp_discriminator_classification"]
        self._amp_metric_sums["grad_penalty"] += metrics["amp_discriminator_grad_penalty"]
        self._amp_metric_sums["policy_mean"] += metrics["amp_discriminator_policy_mean"]
        self._amp_metric_sums["expert_mean"] += metrics["amp_discriminator_expert_mean"]
        self._amp_metric_sums["policy_accuracy"] += metrics["amp_discriminator_policy_accuracy"]
        self._amp_metric_sums["expert_accuracy"] += metrics["amp_discriminator_expert_accuracy"]
        self._amp_metric_sums["accuracy"] += metrics["amp_discriminator_accuracy"]
        self._amp_metric_sums["policy_logit_std"] += metrics["amp_discriminator_policy_logit_std"]
        self._amp_metric_sums["expert_logit_std"] += metrics["amp_discriminator_expert_logit_std"]
        self._amp_metric_count += 1
        return {"amp_discriminator": loss}

    def update(self) -> dict[str, float]:
        if not self.amp_enabled:
            loss_dict = super().update()
            loss_dict.update({
                "Metrics/AMP/enabled": 0.0,
                "Metrics/AMP/training_enabled": 0.0,
                "Metrics/AMP/task_weight": 1.0,
                "Metrics/AMP/style_weight": 0.0,
                "Metrics/AMP/replay_size": 0.0,
            })
            return loss_dict
        self._amp_metric_sums = {
            "classification": 0.0,
            "grad_penalty": 0.0,
            "policy_mean": 0.0,
            "expert_mean": 0.0,
            "policy_accuracy": 0.0,
            "expert_accuracy": 0.0,
            "accuracy": 0.0,
            "policy_logit_std": 0.0,
            "expert_logit_std": 0.0,
        }
        self._amp_metric_count = 0
        loss_dict = super().update()
        count = max(self._amp_metric_count, 1)
        loss_dict.update(
            {
                "amp_reward": self._amp_last_reward,
                "amp_discriminator_classification": self._amp_metric_sums["classification"] / count,
                "amp_discriminator_grad_penalty": self._amp_metric_sums["grad_penalty"] / count,
                "amp_discriminator_policy_mean": self._amp_metric_sums["policy_mean"] / count,
                "amp_discriminator_expert_mean": self._amp_metric_sums["expert_mean"] / count,
                "amp_discriminator_policy_accuracy": self._amp_metric_sums["policy_accuracy"] / count,
                "amp_discriminator_expert_accuracy": self._amp_metric_sums["expert_accuracy"] / count,
                "amp_discriminator_accuracy": self._amp_metric_sums["accuracy"] / count,
                "amp_discriminator_policy_logit_std": self._amp_metric_sums["policy_logit_std"] / count,
                "amp_discriminator_expert_logit_std": self._amp_metric_sums["expert_logit_std"] / count,
                "amp_reward_std": self._amp_last_reward_std,
                "amp_lambda": self._amp_last_lambda,
                "amp_lambda_min": self._amp_last_lambda_min,
                "amp_lambda_max": self._amp_last_lambda_max,
            }
        )
        self.amp_update_count += 1
        loss_dict["Metrics/AMP/enabled"] = 1.0
        loss_dict["Metrics/AMP/training_enabled"] = 1.0
        loss_dict.update(self._take_amp_rollout_metrics())
        return loss_dict

    def _project_action_std(self) -> None:
        super()._project_action_std()
        self._clamp_action_std_per_joint()

    @torch.no_grad()
    def _clamp_action_std_per_joint(self) -> None:
        """Apply A1's anatomical std floors in resolved action order.

        Preserve hip/thigh/calf coefficients 0.05/0.02/0.05. GO2 uses
        0.05 for all joints; both paths project after every optimizer step.
        """
        parameter = self.policy.std if self.policy.noise_std_type == "scalar" else self.policy.log_std
        min_std = getattr(self, "_amp_min_action_std", None)
        if min_std is None:
            base_env = self.env.unwrapped
            robot = base_env.scene["robot"]
            joint_ids = base_env.action_manager.get_term("joint_pos")._joint_ids
            if isinstance(joint_ids, slice):
                joint_ids = list(range(len(robot.joint_names)))[joint_ids]
            coefficients = {"hip": 0.05, "thigh": 0.02, "calf": 0.05}
            joint_names = [robot.joint_names[index] for index in joint_ids]
            try:
                min_normalized = parameter.new_tensor([coefficients[name.split("_")[-2]] for name in joint_names])
            except (KeyError, IndexError) as exc:
                raise ValueError(f"AMP std bounds require A1 hip/thigh/calf joints, got {joint_names}") from exc
            if min_normalized.shape != parameter.shape:
                raise ValueError("AMP action joint order does not match the policy std shape")
            joint_limits = robot.data.joint_pos_limits[0, joint_ids]
            min_std = (min_normalized * (joint_limits[:, 1] - joint_limits[:, 0])).to(parameter)
            if not bool(torch.isfinite(min_std).all()) or not bool((min_std > 0).all()):
                raise ValueError("AMP action std floors require finite positive joint ranges")
            if bool((min_std > self.policy.max_action_std).any()):
                raise ValueError("AMP joint std floor exceeds the policy maximum std")
            self._amp_min_action_std = min_std
        parameter.clamp_(min=min_std if self.policy.noise_std_type == "scalar" else min_std.log())

    def reset_amp_normalizer(self) -> None:
        """Reset AMP statistics to the reference zero/one initialization."""

        self.amp_normalizer.reset_reference()

    def reset_amp_optimizer_state(self) -> None:
        """Reset Adam moments for AMP parameters without touching PPO/CENet."""

        amp_parameter_ids = {id(parameter) for parameter in self.amp_discriminator.parameters()}
        for parameter in list(self.optimizer.state):
            if id(parameter) in amp_parameter_ids:
                self.optimizer.state.pop(parameter, None)

    def reset_amp_replay(self) -> None:
        """Discard all policy transitions kept for AMP discriminator replay."""

        if self.amp_replay is not None:
            self.amp_replay.clear()

    def reset_amp_training_state(self) -> None:
        """Rebuild AMP only; retain policy weights and PPO/CENet Adam moments."""

        for layer in self.amp_discriminator.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.reset_parameters()
        self.reset_amp_normalizer()
        self.reset_amp_optimizer_state()
        self.reset_amp_replay()
        self.amp_update_count = 0
        self._amp_rollout_moments = None
        self._amp_rollout_steps = self._amp_command_steps = 0

    def amp_state_dict(self) -> dict:
        return {
            "amp_enabled": self.amp_enabled,
            "amp_state_contract": "dof_pos+base_lin_vel+base_ang_vel+dof_vel+base_height",
            "amp_state_dim": AMP_STATE_DIM,
            "amp_discriminator_state_dict": self.amp_discriminator.state_dict(),
            "amp_normalizer_state_dict": self.amp_normalizer.state_dict(),
            "amp_update_count": self.amp_update_count,
            "amp_manifest_sha256": self.amp_manifest_sha256,
            "amp_replay_size": len(self.amp_replay) if self.amp_replay is not None else 0,
        }

    def load_amp_state_dict(self, state: dict) -> None:
        if self.amp_enabled and state.get("amp_manifest_sha256") != self.amp_manifest_sha256:
            raise ValueError("AMP manifest hash does not match checkpoint")
        if int(state.get("amp_state_dim", 0)) != AMP_STATE_DIM:
            raise ValueError("AMP checkpoint state width is not 31")
        self.amp_normalizer.load_state_dict(state["amp_normalizer_state_dict"])
        self.amp_discriminator.load_state_dict(state["amp_discriminator_state_dict"])
        if not self.amp_enabled:
            self.amp_manifest_sha256 = state.get("amp_manifest_sha256")
        self.reset_amp_replay()
        self.amp_update_count = int(state.get("amp_update_count", 0))


class DreamWaQAMPOnPolicyRunner(DreamWaQOnPolicyRunner):
    """保存 DreamWaQ 的 CENet/课程状态以及 AMP 判别器状态。"""

    alg: DreamWaQAMPPPO

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # PPO does not retain its VecEnv; terrain-aware AMP needs read-only access
        # to per-environment terrain levels when scaling the reward.
        self.alg.env = self.env
        reward_cfg = getattr(getattr(self.env.unwrapped.cfg, "rewards", None), "base_height_l2", None)
        if reward_cfg is not None:
            self.alg._amp_height_target = float(reward_cfg.params.get("target_height", 0.314))

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        episode_infos = locs.get("ep_infos", [])
        if episode_infos:
            # Terrain reports and posture snapshots can first appear later in a rollout.
            first_info = dict(episode_infos[0])
            for info in episode_infos[1:]:
                for key in info:
                    if key.startswith(("Metrics/base_velocity/terrain/", "Posture/")) and key not in first_info:
                        first_info[key] = torch.empty(0, device=self.device)
            locs = {**locs, "ep_infos": [first_info, *episode_infos[1:]]}
        loss_dict = dict(locs["loss_dict"])
        for key in list(loss_dict):
            if key.startswith("Metrics/AMP/"):
                value = loss_dict.pop(key)
                if self.writer is not None:
                    self.writer.add_scalar(key, value, locs["it"])
        return super().log({**locs, "loss_dict": loss_dict}, width=width, pad=pad)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if getattr(self, "_amp_rebuilt_from_checkpoint", False) and self.log_dir is not None:
            self.save(str(Path(self.log_dir) / "amp_rebuilt_initial.pt"))
            self._amp_rebuilt_from_checkpoint = False
            print("[INFO] Saved initial checkpoint after AMP rebuild and before the first PPO update", flush=True)
        return super().learn(num_learning_iterations, init_at_random_ep_len)

    def save(self, path: str, infos=None):
        # 复用 DreamWaQ runner 的 optimizer/CENet/terrain 保存合同。
        super().save(path, infos)
        saved = torch.load(path, weights_only=False, map_location="cpu")
        saved.update(self.alg.amp_state_dict())
        curriculum = self._velocity_command_curriculum()
        if curriculum is not None:
            saved["command_curriculum_state"] = curriculum.state_dict()
        torch.save(saved, path)

    def _velocity_command_curriculum(self):
        manager = getattr(self.env.unwrapped, "curriculum_manager", None)
        term_cfg = getattr(getattr(manager, "cfg", None), "command_velocity", None)
        term = getattr(term_cfg, "func", None)
        return term if hasattr(term, "state_dict") and hasattr(term, "load_state_dict") else None

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        loaded = torch.load(path, weights_only=False, map_location=map_location)
        manifest_changed = loaded.get("amp_manifest_sha256") != self.alg.amp_manifest_sha256
        reset_amp_on_manifest_change = self.alg.amp_enabled and os.environ.get("GOGO_AMP_RESET_ON_MANIFEST_CHANGE", "0") == "1"
        reset_discriminator = self.alg.amp_enabled and os.environ.get("GOGO_AMP_RESET_DISCRIMINATOR", "0") == "1"
        try:
            result = super().load(path, load_optimizer=load_optimizer, map_location=map_location)
        except ValueError as exc:
            # 旧 27D/早期 AMP checkpoint 只有一个 PPO optimizer 参数组；
            # 不能把它错误地套到新的 actor+critic+discriminator 分组上。
            if not load_optimizer or "parameter groups" not in str(exc):
                raise
            print(
                "[WARNING] AMP checkpoint optimizer groups are incompatible; "
                "restoring weights and terrain, resetting RL optimizer state.",
                flush=True,
            )
            result = super().load(path, load_optimizer=False, map_location=map_location)
            cenet_state = loaded.get("cenet_optimizer_state_dict")
            if cenet_state is not None and getattr(self.alg, "cenet_optimizer", None) is not None:
                try:
                    self.alg.cenet_optimizer.load_state_dict(cenet_state)
                except ValueError:
                    print("[WARNING] CENet optimizer state is incompatible; resetting it.", flush=True)
            self._restore_terrain_curriculum(loaded)
        else:
            if not load_optimizer and "terrain_curriculum_state" in loaded:
                # 重置旧 optimizer 不应丢失 checkpoint 中每个环境的课程等级。
                self._restore_terrain_curriculum(loaded)
        if load_optimizer:
            self.alg.learning_rate = float(self.alg.optimizer.param_groups[0]["lr"])
        if "amp_discriminator_state_dict" in loaded and not (
            reset_discriminator or (manifest_changed and reset_amp_on_manifest_change)
        ):
            self.alg.load_amp_state_dict(loaded)
        elif reset_discriminator:
            self.alg.reset_amp_training_state()
            self._amp_rebuilt_from_checkpoint = True
            optimizer_status = "preserved" if load_optimizer else "reset"
            print(
                "[INFO] AMP discriminator, normalizer, replay and discriminator Adam state reset; "
                f"PPO/CENet weights preserved, optimizer states {optimizer_status}", flush=True,
            )
        elif manifest_changed and reset_amp_on_manifest_change:
            self.alg.reset_amp_training_state()
            self._amp_rebuilt_from_checkpoint = True
            print("[WARNING] AMP manifest changed; resetting discriminator, normalizer, and AMP replay state.", flush=True)
        else:
            print("[WARNING] Checkpoint has no AMP discriminator state; using a fresh discriminator.", flush=True)
        curriculum = self._velocity_command_curriculum()
        if curriculum is not None and "command_curriculum_state" in loaded:
            curriculum.load_state_dict(loaded["command_curriculum_state"])
            print("[INFO] Restored velocity command curriculum ranges and progress", flush=True)
        return result


__all__ = [
    "DreamWaQAMPPPO",
    "DreamWaQAMPOnPolicyRunner",
    "amp_weight_schedule",
    "combine_task_and_amp_reward",
    "gaussian_kl_divergence",
]










