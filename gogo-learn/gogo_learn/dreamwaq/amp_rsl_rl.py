"""按参考 IsaacGym 语义接入 DreamWaQ+AMP。"""

from __future__ import annotations

import hashlib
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

        self.amp_manifest_path = Path(amp_manifest_path).resolve()
        if not self.amp_manifest_path.is_file():
            raise ValueError(f"AMP manifest does not exist: {self.amp_manifest_path}")
        self.amp_manifest_sha256 = _sha256(self.amp_manifest_path)
        self.amp_reward_coef = float(amp_reward_coef)
        self.amp_min_reward_coef = float(os.environ.get("GOGO_AMP_MIN_REWARD_COEF", "0.02"))
        self.amp_max_terrain_level = int(os.environ.get("GOGO_AMP_MAX_TERRAIN_LEVEL", "10"))
        self.amp_feature_ablation = os.environ.get("GOGO_AMP_FEATURE_ABLATION", "full")
        if self.amp_feature_ablation not in AMP_FEATURE_ABLATIONS:
            raise ValueError(f"unknown GOGO_AMP_FEATURE_ABLATION: {self.amp_feature_ablation!r}")
        self.amp_time_step = float(amp_time_step)
        self.amp_task_reward_lerp = float(amp_task_reward_lerp)
        self.amp_reward_mode = str(amp_reward_mode).strip().lower()
        if self.amp_reward_mode not in {"lerp", "additive"}:
            raise ValueError(
                f"amp_reward_mode must be 'lerp' or 'additive', got {amp_reward_mode!r}"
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
        )
        if self.amp_dataset.state_dim != AMP_STATE_DIM:
            raise ValueError(
                f"AMP dataset state width {self.amp_dataset.state_dim} does not match {AMP_STATE_DIM}"
            )
        self.amp_normalizer: AMPStateNormalizer = self.amp_dataset.normalizer.to(self.device)
        self.amp_discriminator = AMPDiscriminator(
            state_dim=AMP_STATE_DIM,
            hidden_dims=tuple(amp_discriminator_hidden_dims),
        ).to(self.device)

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
        )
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

    def act(self, obs):
        state = obs["amp_state"].detach()
        if state.shape[-1] != AMP_STATE_DIM:
            raise ValueError(f"environment AMP state must be {AMP_STATE_DIM}D, got {tuple(state.shape)}")
        if not bool(torch.isfinite(state).all()):
            raise FloatingPointError("environment AMP state contains NaN/Inf")
        self._amp_current_state = state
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
        if self.amp_reward_mode == "additive":
            final_reward = combine_task_and_amp_reward(task_reward, disc_reward)
            reported_lambda = 1.0
        else:
            lerp = self.amp_task_reward_lerp
            final_reward = (1.0 - lerp) * disc_reward + lerp * task_reward
            reported_lambda = lerp
        if not bool(torch.isfinite(final_reward).all()):
            raise FloatingPointError("combined AMP reward contains NaN/Inf")
        self._amp_last_reward = float(disc_reward.mean().item())
        self._amp_last_reward_std = float(disc_reward.std(unbiased=False).item())
        self._amp_last_lambda = reported_lambda
        self._amp_last_lambda_min = reported_lambda
        self._amp_last_lambda_max = reported_lambda

        # Reference stores ALL transitions, no command or terrain gating.
        self.amp_replay.insert(
            apply_amp_feature_ablation(self._amp_current_state, self.amp_feature_ablation),
            apply_amp_feature_ablation(next_state, self.amp_feature_ablation),
            torch.zeros(self._amp_current_state.shape[0], dtype=torch.long, device=self.device),
        )

        corrected_obs = obs.clone()
        corrected_obs["amp_state"] = next_state
        super().process_env_step(corrected_obs, final_reward, dones, extras)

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
        del current_mean, current_std, privileged_velocity, use_estimator_mask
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
        # Reference per-joint min_std clamp after every PPO update
        self._clamp_action_std_per_joint()
        return loss_dict

    def _clamp_action_std_per_joint(self) -> None:
        """Clamp actor std to reference per-joint minimums scaled by joint range.

        Reference: min_normalized_std = [0.05, 0.02, 0.05] * 4
        multiplied by each joint's range, applied after every optimizer step.
        """
        min_normalized = torch.tensor(
            [0.05, 0.02, 0.05] * 4,
            device=self.policy.action_std.device,
            dtype=self.policy.action_std.dtype,
        )
        joint_limits = self.env.unwrapped.scene["robot"].data.joint_pos_limits
        # Shape is (num_envs, num_joints, 2); take env 0 since all envs share limits
        joint_range = joint_limits[0, :, 1] - joint_limits[0, :, 0]
        min_std = min_normalized * joint_range
        with torch.no_grad():
            self.policy.std.data.clamp_(min=min_std)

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

        self.amp_replay.clear()

    def amp_state_dict(self) -> dict:
        return {
            "amp_state_contract": "dof_pos+base_lin_vel+base_ang_vel+dof_vel+base_height",
            "amp_state_dim": AMP_STATE_DIM,
            "amp_discriminator_state_dict": self.amp_discriminator.state_dict(),
            "amp_normalizer_state_dict": self.amp_normalizer.state_dict(),
            "amp_update_count": self.amp_update_count,
            "amp_manifest_sha256": self.amp_manifest_sha256,
            "amp_replay_size": len(self.amp_replay),
        }

    def load_amp_state_dict(self, state: dict) -> None:
        if state.get("amp_manifest_sha256") != self.amp_manifest_sha256:
            raise ValueError("AMP manifest hash does not match checkpoint")
        if int(state.get("amp_state_dim", 0)) != AMP_STATE_DIM:
            raise ValueError("AMP checkpoint state width is not 31")
        self.amp_discriminator.load_state_dict(state["amp_discriminator_state_dict"])
        self.amp_normalizer.load_state_dict(state["amp_normalizer_state_dict"])
        self.amp_replay.clear()
        self.amp_update_count = int(state.get("amp_update_count", 0))


class DreamWaQAMPOnPolicyRunner(DreamWaQOnPolicyRunner):
    """保存 DreamWaQ 的 CENet/课程状态以及 AMP 判别器状态。"""

    alg: DreamWaQAMPPPO

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # PPO does not retain its VecEnv; terrain-aware AMP needs read-only access
        # to per-environment terrain levels when scaling the reward.
        self.alg.env = self.env

    def save(self, path: str, infos=None):
        # 复用 DreamWaQ runner 的 optimizer/CENet/terrain 保存合同。
        super().save(path, infos)
        saved = torch.load(path, weights_only=False, map_location="cpu")
        saved.update(self.alg.amp_state_dict())
        torch.save(saved, path)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        loaded = torch.load(path, weights_only=False, map_location=map_location)
        manifest_changed = loaded.get("amp_manifest_sha256") != self.alg.amp_manifest_sha256
        reset_amp_on_manifest_change = os.environ.get("GOGO_AMP_RESET_ON_MANIFEST_CHANGE", "0") == "1"
        reset_discriminator = os.environ.get("GOGO_AMP_RESET_DISCRIMINATOR", "0") == "1"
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
        if "amp_discriminator_state_dict" in loaded and not (
            reset_discriminator or (manifest_changed and reset_amp_on_manifest_change)
        ):
            self.alg.load_amp_state_dict(loaded)
        elif reset_discriminator:
            print("[WARNING] AMP discriminator reset by GOGO_AMP_RESET_DISCRIMINATOR=1", flush=True)
        elif manifest_changed and reset_amp_on_manifest_change:
            print("[WARNING] AMP manifest changed; resetting discriminator, normalizer, and AMP replay state.", flush=True)
        else:
            print("[WARNING] Checkpoint has no AMP discriminator state; using a fresh discriminator.", flush=True)
        return result


__all__ = [
    "DreamWaQAMPPPO",
    "DreamWaQAMPOnPolicyRunner",
    "amp_weight_schedule",
    "combine_task_and_amp_reward",
    "gaussian_kl_divergence",
]










