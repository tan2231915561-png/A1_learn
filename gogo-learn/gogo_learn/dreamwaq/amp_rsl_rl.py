"""Gated AMP integration for the existing DreamWaQ PPO implementation."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import torch

from rsl_rl.runners import OnPolicyRunner

from .amp_style import AMPDiscriminator, AMPExpertDataset, AMPReplayBuffer, discriminator_step
from .rsl_rl import DreamWaQPPO


def amp_weight_schedule(update_count: int, *, maximum: float) -> float:
    if int(update_count) < 25:
        return min(0.02, float(maximum))
    if int(update_count) < 75:
        return min(0.03, float(maximum))
    return min(0.05, float(maximum))


def gaussian_kl_divergence(
    current_mean: torch.Tensor,
    current_std: torch.Tensor,
    anchor_mean: torch.Tensor,
    anchor_std: torch.Tensor,
) -> torch.Tensor:
    current_std = current_std.clamp(min=1.0e-5)
    anchor_std = anchor_std.clamp(min=1.0e-5)
    return torch.sum(
        torch.log(anchor_std / current_std)
        + (torch.square(current_std) + torch.square(current_mean - anchor_mean)) / (2.0 * torch.square(anchor_std))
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
    """DreamWaQ PPO with gated, detached AMP rewards and an independent discriminator optimizer."""

    def __init__(
        self,
        *args: Any,
        amp_manifest_path: str,
        amp_max_weight: float = 0.05,
        amp_anchor_kl_coef: float = 0.02,
        amp_discriminator_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        amp_discriminator_lr: float = 2.0e-5,
        amp_replay_buffer_size: int = 100_000,
        amp_batch_size: int = 256,
        amp_discriminator_updates: int = 1,
        amp_gradient_penalty_coef: float = 10.0,
        amp_instance_noise_std: float = 0.10,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.amp_manifest_path = Path(amp_manifest_path).resolve()
        if not self.amp_manifest_path.is_file():
            raise ValueError(f"AMP manifest does not exist: {self.amp_manifest_path}")
        self.amp_manifest_sha256 = _sha256(self.amp_manifest_path)
        self.amp_dataset = AMPExpertDataset(self.amp_manifest_path, device=self.device)
        self.amp_normalizer = self.amp_dataset.normalizer.to(self.device)
        self.amp_discriminator = AMPDiscriminator(
            state_dim=self.amp_dataset.state_dim,
            hidden_dims=tuple(amp_discriminator_hidden_dims),
        ).to(self.device)
        self.amp_optimizer = torch.optim.Adam(
            self.amp_discriminator.parameters(),
            lr=float(amp_discriminator_lr),
            weight_decay=1.0e-4,
        )
        self.amp_replay = AMPReplayBuffer(
            capacity=int(amp_replay_buffer_size),
            state_dim=self.amp_dataset.state_dim,
            device=self.device,
        )
        self.amp_max_weight = float(amp_max_weight)
        self.amp_anchor_kl_coef = float(amp_anchor_kl_coef)
        self.amp_batch_size = int(amp_batch_size)
        self.amp_discriminator_updates = int(amp_discriminator_updates)
        self.amp_gradient_penalty_coef = float(amp_gradient_penalty_coef)
        self.amp_instance_noise_std = float(amp_instance_noise_std)
        self.amp_update_count = 0
        self.anchor_policy = None
        self._amp_current_state = None
        self._amp_current_style = None
        self._amp_current_gate = None
        self._amp_last_reward_raw = 0.0
        self._amp_last_reward_weighted = 0.0
        self._amp_last_gate_fraction = 0.0

    def set_anchor_from_current_policy(self) -> None:
        self.anchor_policy = copy.deepcopy(self.policy).to(self.device).eval()
        self.anchor_policy.requires_grad_(False)

    def act(self, obs):
        self._amp_current_state = obs["amp_state"].detach()
        self._amp_current_style = obs["amp_style"].reshape(-1).to(dtype=torch.long).detach()
        self._amp_current_gate = obs["amp_gate"].reshape(-1).detach()
        return super().act(obs)

    def process_env_step(self, obs, rewards, dones, extras):
        if self._amp_current_state is None:
            raise RuntimeError("AMP act() must be called before process_env_step()")
        next_state = obs["amp_state"].detach()
        done_mask = dones.reshape(-1).to(dtype=torch.bool)
        valid_gate = self._amp_current_gate * (~done_mask).to(dtype=self._amp_current_gate.dtype)
        raw_style_reward = self.amp_discriminator.reward(
            self._amp_current_state,
            next_state,
            self.amp_normalizer,
        )
        weight = amp_weight_schedule(self.amp_update_count, maximum=self.amp_max_weight)
        weighted = float(weight) * valid_gate * raw_style_reward
        valid = valid_gate > 0.0
        if valid.any():
            self.amp_replay.insert(
                self._amp_current_state[valid],
                next_state[valid],
                self._amp_current_style[valid],
            )
        self._amp_last_reward_raw = float(raw_style_reward[valid].mean().item()) if valid.any() else 0.0
        self._amp_last_reward_weighted = float(weighted.mean().item())
        self._amp_last_gate_fraction = float(valid.float().mean().item())
        super().process_env_step(obs, rewards + weighted, dones, extras)

    def update(self) -> dict[str, float]:
        disc_metrics = {
            "amp_disc_loss": 0.0,
            "amp_disc_classification": 0.0,
            "amp_disc_grad_penalty": 0.0,
            "amp_disc_accuracy_policy": 0.0,
            "amp_disc_accuracy_expert": 0.0,
        }
        updates = 0
        if len(self.amp_replay) >= min(self.amp_batch_size, 64):
            for _ in range(self.amp_discriminator_updates):
                state, next_state, styles = self.amp_replay.sample(self.amp_batch_size)
                result = discriminator_step(
                    self.amp_discriminator,
                    self.amp_optimizer,
                    self.amp_normalizer,
                    policy_state=state,
                    policy_next_state=next_state,
                    style_ids=styles,
                    expert_dataset=self.amp_dataset,
                    gradient_penalty_coef=self.amp_gradient_penalty_coef,
                    instance_noise_std=self.amp_instance_noise_std,
                )
                for key, value in result.items():
                    disc_metrics[f"amp_{key}"] += value
                updates += 1
        if updates:
            for key in disc_metrics:
                disc_metrics[key] /= updates
        loss_dict = super().update()
        loss_dict.update(disc_metrics)
        loss_dict.update(
            {
                "amp_style_reward_raw": self._amp_last_reward_raw,
                "amp_style_reward_weighted": self._amp_last_reward_weighted,
                "amp_gate_fraction": self._amp_last_gate_fraction,
                "amp_lambda": amp_weight_schedule(self.amp_update_count, maximum=self.amp_max_weight),
            }
        )
        self.amp_update_count += 1
        return loss_dict

    def extra_policy_losses(
        self,
        *,
        obs_batch,
        current_mean: torch.Tensor,
        current_std: torch.Tensor,
        privileged_velocity: torch.Tensor | None,
        use_estimator_mask: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        if self.anchor_policy is None or self.amp_anchor_kl_coef <= 0.0:
            return {}
        with torch.no_grad():
            anchor_mean = self.anchor_policy.compute_action_mean(
                obs_batch,
                deterministic_cenet=True,
                privileged_velocity=privileged_velocity,
                use_estimator_mask=use_estimator_mask,
            )
            self.anchor_policy._update_distribution(anchor_mean)
            anchor_std = self.anchor_policy.action_std
        raw_kl = gaussian_kl_divergence(current_mean, current_std, anchor_mean, anchor_std).mean()
        return {"amp_anchor_kl": float(self.amp_anchor_kl_coef) * raw_kl}

    def amp_state_dict(self) -> dict:
        return {
            "amp_discriminator_state_dict": self.amp_discriminator.state_dict(),
            "amp_optimizer_state_dict": self.amp_optimizer.state_dict(),
            "amp_normalizer_state_dict": self.amp_normalizer.state_dict(),
            "amp_replay_state": self.amp_replay.state_dict(),
            "amp_anchor_state_dict": None if self.anchor_policy is None else self.anchor_policy.state_dict(),
            "amp_update_count": self.amp_update_count,
            "amp_manifest_sha256": self.amp_manifest_sha256,
        }

    def load_amp_state_dict(self, state: dict) -> None:
        if state["amp_manifest_sha256"] != self.amp_manifest_sha256:
            raise ValueError("AMP manifest hash does not match checkpoint")
        self.amp_discriminator.load_state_dict(state["amp_discriminator_state_dict"])
        self.amp_optimizer.load_state_dict(state["amp_optimizer_state_dict"])
        self.amp_normalizer.load_state_dict(state["amp_normalizer_state_dict"])
        self.amp_replay.load_state_dict(state["amp_replay_state"])
        self.set_anchor_from_current_policy()
        if state.get("amp_anchor_state_dict") is not None:
            self.anchor_policy.load_state_dict(state["amp_anchor_state_dict"])
        self.amp_update_count = int(state["amp_update_count"])


class DreamWaQAMPOnPolicyRunner(OnPolicyRunner):
    """OnPolicyRunner that persists the AMP discriminator and frozen anchor."""

    alg: DreamWaQAMPPPO

    def save(self, path: str, infos=None):
        saved = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        saved.update(self.alg.amp_state_dict())
        torch.save(saved, path)
        if hasattr(self, "logger_type") and self.logger_type in ["neptune", "wandb"]:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        loaded = torch.load(path, weights_only=False, map_location=map_location)
        resumed = self.alg.policy.load_state_dict(loaded["model_state_dict"])
        if load_optimizer and resumed:
            self.alg.optimizer.load_state_dict(loaded["optimizer_state_dict"])
        if "amp_discriminator_state_dict" in loaded:
            self.alg.load_amp_state_dict(loaded)
        else:
            self.alg.set_anchor_from_current_policy()
        if resumed:
            self.current_learning_iteration = int(loaded["iter"])
        return loaded.get("infos")


__all__ = [
    "DreamWaQAMPPPO",
    "DreamWaQAMPOnPolicyRunner",
    "amp_weight_schedule",
    "gaussian_kl_divergence",
]
