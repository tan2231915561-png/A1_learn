from __future__ import annotations

import hashlib
import json
import math
import os
import traceback
from collections.abc import Mapping
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner

from gogo_learn.dreamwaq.amp_contract import AMP_STATE_DIM, replace_terminal_next_state
from gogo_learn.dreamwaq.amp_style import (
    AMPDiscriminator,
    AMPExpertDataset,
    AMPReplayBuffer,
    AMPStateNormalizer,
    amp_discriminator_mse_loss,
)
from gogo_learn.amp_mlp.numerical_diagnostics import (
    NumericalAnomalyError,
    NumericalTraceCollector,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _diagnostic_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value == "":
        return float(default)
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return parsed


def _diagnostic_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return int(default)
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return parsed


def _diagnostic_flag(name: str, default: bool = True) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


class AMPMLPPPO(PPO):
    """Standard rsl_rl PPO with a reference-style 31D AMP discriminator.

    The policy remains the installed rsl_rl ``ActorCritic`` MLP.  The AMP
    state is consumed only by this algorithm and never concatenated into the
    actor/critic observation groups.
    """

    def __init__(
        self,
        *args: Any,
        amp_manifest_path: str,
        amp_reward_coef: float = 0.5,
        amp_discriminator_hidden_dims: tuple[int, ...] | list[int] = (1024, 512),
        amp_replay_buffer_size: int = 1_000_000,
        amp_batch_size: int = 24576,
        amp_gradient_penalty_coef: float = 10.0,
        amp_instance_noise_std: float = 0.0,
        amp_time_step: float = 0.02,
        amp_task_reward_lerp: float = 0.1,
        amp_reward_mode: str = "additive",
        **kwargs: Any,
    ) -> None:
        self.amp_enabled = os.environ.get("GOGO_DISABLE_AMP", "0").strip().lower() not in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.amp_reward_mode = str(amp_reward_mode).strip().lower()
        self.amp_task_reward_lerp = float(amp_task_reward_lerp)
        if self.amp_reward_mode not in {"additive", "lerp"}:
            raise ValueError("AMPMLPPPO amp_reward_mode must be 'additive' or 'lerp'")
        if not 0.0 <= self.amp_task_reward_lerp <= 1.0:
            raise ValueError("amp_task_reward_lerp must be in [0, 1]")
        kwargs.pop("share_cnn_encoders", None)
        optimizer = kwargs.pop("optimizer", "adam")
        if optimizer != "adam":
            raise ValueError(f"AMPMLPPPO only supports optimizer='adam', got {optimizer!r}")
        super().__init__(*args, **kwargs)

        self.amp_manifest_path = Path(amp_manifest_path).resolve()
        if not self.amp_manifest_path.is_file():
            raise ValueError(f"AMP manifest does not exist: {self.amp_manifest_path}")
        self.amp_manifest_sha256 = _sha256(self.amp_manifest_path)
        self.amp_reward_coef = float(amp_reward_coef)
        self.amp_time_step = float(amp_time_step)
        self.amp_batch_size = int(amp_batch_size)
        self.amp_gradient_penalty_coef = float(amp_gradient_penalty_coef)
        self.amp_instance_noise_std = float(amp_instance_noise_std)
        if self.amp_reward_coef < 0.0 or self.amp_time_step <= 0.0:
            raise ValueError("amp_reward_coef must be non-negative and amp_time_step must be positive")
        if self.amp_batch_size <= 0 or self.amp_gradient_penalty_coef < 0.0:
            raise ValueError("AMP batch size must be positive and gradient penalty must be non-negative")

        self.amp_dataset = AMPExpertDataset(self.amp_manifest_path, device=self.device)
        if self.amp_dataset.state_dim != AMP_STATE_DIM:
            raise ValueError(
                f"AMP dataset state width {self.amp_dataset.state_dim} does not match {AMP_STATE_DIM}"
            )
        self.amp_normalizer: AMPStateNormalizer = self.amp_dataset.normalizer.to(self.device)
        self.amp_discriminator = AMPDiscriminator(
            state_dim=AMP_STATE_DIM,
            hidden_dims=tuple(amp_discriminator_hidden_dims),
        ).to(self.device)
        self._amp_policy_parameters = list(self.policy.parameters())
        discriminator_layers = list(self.amp_discriminator.net.children())
        if not discriminator_layers or not isinstance(discriminator_layers[-1], nn.Linear):
            raise ValueError("AMP discriminator must end in a linear head")
        trunk_parameters = [parameter for layer in discriminator_layers[:-1] for parameter in layer.parameters()]
        head_parameters = list(discriminator_layers[-1].parameters())
        self._amp_discriminator_parameters = list(self.amp_discriminator.parameters())
        self.optimizer = torch.optim.Adam(
            [
                {"params": self._amp_policy_parameters, "name": "actor_critic"},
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
        self.amp_update_count = 0
        self._amp_current_state: torch.Tensor | None = None
        self._amp_last_reward = 0.0
        self._amp_last_reward_std = 0.0
        self._amp_metric_sums: dict[str, float] = {}
        self._amp_metric_count = 0
        self._amp_last_failure_context: dict[str, Any] = {}
        self._amp_diagnostics_enabled = os.environ.get("GOGO_NUMERICAL_DIAGNOSTICS", "1").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        diagnostic_thresholds = {
            "environment_observations/policy": _diagnostic_float("GOGO_MLP_DIAG_INPUT_MAX", 32.0),
            "environment_observations/critic": _diagnostic_float("GOGO_MLP_DIAG_INPUT_MAX", 32.0),
            "environment_observations/amp_state": _diagnostic_float("GOGO_MLP_DIAG_AMP_STATE_MAX", 64.0),
            "bootstrap_observations/policy": _diagnostic_float("GOGO_MLP_DIAG_INPUT_MAX", 32.0),
            "bootstrap_observations/critic": _diagnostic_float("GOGO_MLP_DIAG_INPUT_MAX", 32.0),
            "update_observations/policy": _diagnostic_float("GOGO_MLP_DIAG_INPUT_MAX", 32.0),
            "update_observations/critic": _diagnostic_float("GOGO_MLP_DIAG_INPUT_MAX", 32.0),
            "environment_step_observations/policy": _diagnostic_float("GOGO_MLP_DIAG_INPUT_MAX", 32.0),
            "environment_step_observations/critic": _diagnostic_float("GOGO_MLP_DIAG_INPUT_MAX", 32.0),
            "environment_step_observations/amp_state": _diagnostic_float("GOGO_MLP_DIAG_AMP_STATE_MAX", 64.0),
            "mlp/actor/input": _diagnostic_float("GOGO_MLP_DIAG_INPUT_MAX", 32.0),
            "mlp/critic/input": _diagnostic_float("GOGO_MLP_DIAG_INPUT_MAX", 32.0),
            "mlp/actor/action_mean": _diagnostic_float("GOGO_MLP_DIAG_ACTION_MAX", 32.0),
            "mlp/actor/action_std": _diagnostic_float("GOGO_MLP_DIAG_STD_MAX", 32.0),
            "mlp/actor/action_sample": _diagnostic_float("GOGO_MLP_DIAG_ACTION_MAX", 32.0),
            "policy_action": _diagnostic_float("GOGO_MLP_DIAG_ACTION_MAX", 32.0),
            "policy_action_delta": _diagnostic_float("GOGO_MLP_DIAG_ACTION_DELTA_MAX", 32.0),
            "environment_step/raw_action": _diagnostic_float("GOGO_MLP_DIAG_ACTION_MAX", 32.0),
            "environment_step/action_manager_action": _diagnostic_float("GOGO_MLP_DIAG_ACTION_MAX", 32.0),
            "environment_step/processed_action": _diagnostic_float("GOGO_MLP_DIAG_ACTION_MAX", 32.0),
        }
        self._amp_diagnostic_collector = NumericalTraceCollector(
            thresholds=diagnostic_thresholds,
            ring_size=_diagnostic_int("GOGO_MLP_DIAG_RING_SIZE", 64),
            enabled=self._amp_diagnostics_enabled,
            raise_on_anomaly=_diagnostic_flag("GOGO_MLP_DIAG_RAISE", True),
        )
        self._amp_runtime_diagnostics: dict[str, dict[str, Any]] = {}
        self._amp_gradient_diagnostics: dict[str, dict[str, Any]] = {}
        self._amp_gradient_norm_threshold = _diagnostic_float("GOGO_MLP_DIAG_GRAD_NORM_MAX", 1.0e18)
        self._amp_rollout_step = 0
        self._amp_last_action: torch.Tensor | None = None
        if not self.amp_enabled:
            print("[INFO] AMP disabled: task reward and PPO updates only", flush=True)

    def act(self, obs):
        if self._amp_rollout_step == 0:
            self._begin_runtime_diagnostics()
        self._record_observation_diagnostics("environment_observations", obs)
        self._require_finite_observations("environment observations", obs)
        self._record_mlp_inputs(obs)
        action = super().act(obs)
        self._record_runtime_tensor("mlp/actor/action_sample", action)
        self._record_runtime_tensor("mlp/actor/action_mean", self.policy.action_mean)
        self._record_runtime_tensor("mlp/actor/action_std", self.policy.action_std)
        self._record_runtime_tensor("mlp/actor/action_log_prob", self.transition.actions_log_prob)
        self._record_runtime_tensor("mlp/critic/value", self.transition.values)
        self._record_runtime_tensor("mlp/actor/entropy", self.policy.entropy)
        self._record_runtime_tensor("policy_action", action)
        if self._amp_last_action is not None and self._amp_last_action.shape == action.shape:
            self._record_runtime_tensor("policy_action_delta", action - self._amp_last_action)
        self._amp_last_action = action.detach().clone()
        self._amp_rollout_step += 1
        if not self.amp_enabled:
            self._amp_current_state = None
            return action
        state = obs["amp_state"].detach()
        if state.shape[-1] != AMP_STATE_DIM:
            raise ValueError(f"environment AMP state must be {AMP_STATE_DIM}D, got {tuple(state.shape)}")
        if not bool(torch.isfinite(state).all()):
            raise FloatingPointError("environment AMP state contains NaN/Inf")
        self._amp_current_state = state
        return action

    def _record_mlp_inputs(self, obs) -> None:
        if not self._amp_diagnostics_enabled:
            return
        actor_input = self.policy.get_actor_obs(obs)
        critic_input = self.policy.get_critic_obs(obs)
        self._record_runtime_tensor("mlp/actor/input", actor_input)
        self._record_runtime_tensor("mlp/critic/input", critic_input)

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
        self._record_observation_diagnostics("environment_observations", obs)
        self._record_runtime_tensor("environment_rewards", rewards)
        self._record_runtime_tensor("environment_dones", dones)
        self._record_extra_diagnostics(extras)
        self._require_finite_observations("environment observations", obs)
        self._require_finite_tensor("environment rewards", rewards)
        if not self.amp_enabled:
            super().process_env_step(obs, rewards, dones, extras)
            return
        if self._amp_current_state is None:
            raise RuntimeError("AMP act() must be called before process_env_step()")
        current_state = self._amp_current_state
        next_state = self._terminal_corrected_next_state(obs, dones, extras)
        self._record_runtime_tensor("amp_current_state", current_state)
        self._record_runtime_tensor("amp_next_state", next_state)
        disc_reward = self.amp_discriminator.reward(
            current_state,
            next_state,
            self.amp_normalizer,
            amp_reward_coef=self.amp_reward_coef,
            time_step=self.amp_time_step,
        )
        task_reward = rewards.detach().clone().reshape(disc_reward.shape)
        self._record_runtime_tensor("task_reward", task_reward)
        self._record_runtime_tensor("amp_reward", disc_reward)
        if self.amp_reward_mode == "additive":
            final_reward = task_reward + disc_reward
        else:
            # Match the existing reference-compatible DreamWaQ AMP contract:
            # task_reward_lerp=0.1 means 10% task and 90% AMP.
            final_reward = (
                (1.0 - self.amp_task_reward_lerp) * disc_reward
                + self.amp_task_reward_lerp * task_reward
            )
        if not bool(torch.isfinite(final_reward).all()):
            raise FloatingPointError("combined AMP reward contains NaN/Inf")
        self._record_runtime_tensor("final_reward", final_reward)
        self._amp_last_reward = float(disc_reward.mean().item())
        self._amp_last_reward_std = float(disc_reward.std(unbiased=False).item())
        self.amp_replay.insert(
            current_state,
            next_state,
            torch.zeros(current_state.shape[0], dtype=torch.long, device=self.device),
        )
        super().process_env_step(obs, final_reward, dones, extras)
        self._amp_current_state = None

    def compute_returns(self, obs):
        self._record_observation_diagnostics("bootstrap_observations", obs)
        self._require_finite_observations("bootstrap observations", obs)
        self._record_mlp_inputs(obs)
        super().compute_returns(obs)
        self._record_runtime_tensor("rollout_returns", self.storage.returns)
        self._record_runtime_tensor("rollout_advantages", self.storage.advantages)
        self._record_runtime_tensor("ppo/rollout_returns", self.storage.returns)
        self._record_runtime_tensor("ppo/rollout_advantages", self.storage.advantages)
        self._require_finite_tensor("rollout returns", self.storage.returns)
        self._require_finite_tensor("rollout advantages", self.storage.advantages)

    def _amp_training_loss(
        self,
        policy_state: torch.Tensor,
        policy_next_state: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        policy_state = policy_state.detach()
        policy_next_state = policy_next_state.detach()
        self._record_runtime_tensor("amp_training/policy_state", policy_state)
        self._record_runtime_tensor("amp_training/policy_next_state", policy_next_state)
        expert_state, expert_next_state = self.amp_dataset.sample_random(policy_state.shape[0])
        self._record_runtime_tensor("amp_training/expert_state", expert_state)
        self._record_runtime_tensor("amp_training/expert_next_state", expert_next_state)
        policy_state_n = self.amp_normalizer(policy_state)
        policy_next_n = self.amp_normalizer(policy_next_state)
        expert_state_n = self.amp_normalizer(expert_state)
        expert_next_n = self.amp_normalizer(expert_next_state)
        self._record_runtime_tensor("amp_training/policy_state_normalized", policy_state_n)
        self._record_runtime_tensor("amp_training/expert_state_normalized", expert_state_n)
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
        self._record_runtime_tensor("amp_training/policy_logits", policy_logits)
        self._record_runtime_tensor("amp_training/expert_logits", expert_logits)
        self._record_runtime_tensor("amp_training/classification_loss", classification)
        self._record_runtime_tensor("amp_training/gradient_penalty", grad_penalty)
        self._record_runtime_tensor("amp_training/discriminator_loss", loss)
        with torch.no_grad():
            policy_accuracy = (policy_logits < 0.0).float().mean()
            expert_accuracy = (expert_logits >= 0.0).float().mean()
            metrics = {
                "amp_discriminator": float(loss.item()),
                "amp_discriminator_classification": float(classification.item()),
                "amp_discriminator_grad_penalty": float(grad_penalty.item()),
                "amp_discriminator_policy_mean": float(policy_logits.mean().item()),
                "amp_discriminator_expert_mean": float(expert_logits.mean().item()),
                "amp_discriminator_policy_accuracy": float(policy_accuracy.item()),
                "amp_discriminator_expert_accuracy": float(expert_accuracy.item()),
                "amp_discriminator_accuracy": float((policy_accuracy + expert_accuracy).mul(0.5).item()),
                "amp_discriminator_policy_logit_std": float(policy_logits.std(unbiased=False).item()),
                "amp_discriminator_expert_logit_std": float(expert_logits.std(unbiased=False).item()),
            }
        self.amp_normalizer.update(policy_state)
        self.amp_normalizer.update(expert_state)
        return loss, metrics

    def _adapt_learning_rate(self, sigma_batch, old_sigma_batch, mu_batch, old_mu_batch) -> None:
        if self.desired_kl is None or self.schedule != "adaptive":
            return
        with torch.inference_mode():
            kl = torch.sum(
                torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                / (2.0 * torch.square(sigma_batch))
                - 0.5,
                dim=-1,
            )
            kl_mean = torch.mean(kl)
            if self.is_multi_gpu:
                torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                kl_mean /= self.gpu_world_size
            if self.gpu_global_rank == 0:
                if kl_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
                elif 0.0 < kl_mean < self.desired_kl / 2.0:
                    self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
            if self.is_multi_gpu:
                lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                torch.distributed.broadcast(lr_tensor, src=0)
                self.learning_rate = lr_tensor.item()
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate

    def update(self) -> dict[str, float]:  # noqa: C901
        if self.policy.is_recurrent:
            raise RuntimeError("AMPMLPPPO requires the standard non-recurrent ActorCritic")
        if self.rnd is not None or self.symmetry is not None:
            raise RuntimeError("AMPMLPPPO does not support RND or symmetry in the parity path")

        keys = (
            "amp_discriminator_classification",
            "amp_discriminator_grad_penalty",
            "amp_discriminator_policy_mean",
            "amp_discriminator_expert_mean",
            "amp_discriminator_policy_accuracy",
            "amp_discriminator_expert_accuracy",
            "amp_discriminator_accuracy",
            "amp_discriminator_policy_logit_std",
            "amp_discriminator_expert_logit_std",
        )
        self._amp_metric_sums = {key: 0.0 for key in keys}
        self._amp_metric_count = 0
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_amp_loss = 0.0
        self._record_runtime_tensor("update/rollout_returns", self.storage.returns)
        self._record_runtime_tensor("update/rollout_advantages", self.storage.advantages)
        self._require_finite_tensor("rollout returns", self.storage.returns)
        self._require_finite_tensor("rollout advantages", self.storage.advantages)
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for update_batch, (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
        ) in enumerate(generator):
            del hid_states_batch
            self._amp_last_failure_context = {
                "update_batch": int(update_batch),
                "learning_rate": float(self.learning_rate),
                "amp_update_count": int(self.amp_update_count),
                "num_learning_epochs": int(self.num_learning_epochs),
                "num_mini_batches": int(self.num_mini_batches),
            }
            self._record_observation_diagnostics("update_observations", obs_batch)
            self._record_mlp_inputs(obs_batch)
            self._record_runtime_tensor("update/actions", actions_batch)
            self._record_runtime_tensor("update/target_values", target_values_batch)
            self._record_runtime_tensor("update/advantages", advantages_batch)
            self._record_runtime_tensor("update/returns", returns_batch)
            self._record_runtime_tensor("update/old_actions_log_prob", old_actions_log_prob_batch)
            self._record_runtime_tensor("update/old_action_mean", old_mu_batch)
            self._record_runtime_tensor("update/old_action_std", old_sigma_batch)
            self._require_finite_observations("PPO mini-batch observations", obs_batch)
            self._require_finite_tensor("target_values_batch", target_values_batch)
            self._require_finite_tensor("advantages_batch", advantages_batch)
            self._require_finite_tensor("returns_batch", returns_batch)
            self._require_finite_parameters("policy parameters before update", self._amp_policy_parameters)
            self._require_finite_parameters(
                "AMP discriminator parameters before update", self._amp_discriminator_parameters
            )
            self._record_named_parameters("parameters/actor/before", self.policy.actor)
            self._record_named_parameters("parameters/critic/before", self.policy.critic)
            self._record_named_parameters("parameters/amp_discriminator/before", self.amp_discriminator)
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)
            self.policy.act(obs_batch, masks=masks_batch)
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(obs_batch, masks=masks_batch)
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std
            entropy_batch = self.policy.entropy
            self._record_runtime_tensor("mlp/actor/action_log_prob_update", actions_log_prob_batch)
            self._record_runtime_tensor("mlp/actor/action_mean_update", mu_batch)
            self._record_runtime_tensor("mlp/actor/action_std_update", sigma_batch)
            self._record_runtime_tensor("mlp/critic/value_update", value_batch)
            self._record_runtime_tensor("mlp/actor/entropy_update", entropy_batch)
            self._record_runtime_tensor("update/value_batch", value_batch)
            self._record_runtime_tensor("update/action_mean", mu_batch)
            self._record_runtime_tensor("update/action_std", sigma_batch)
            self._record_runtime_tensor("update/entropy", entropy_batch)
            self._require_finite_tensor("value_batch", value_batch)
            self._require_finite_tensor("action_mean", mu_batch)
            self._require_finite_tensor("action_std", sigma_batch)
            self._require_finite_tensor("entropy", entropy_batch)
            self._adapt_learning_rate(sigma_batch, old_sigma_batch, mu_batch, old_mu_batch)

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
            self._record_runtime_tensor("update/ratio", ratio)
            self._record_runtime_tensor("update/surrogate", surrogate)
            self._record_runtime_tensor("ppo/ratio", ratio)
            self._record_runtime_tensor("ppo/surrogate", surrogate)
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_loss = torch.max(
                    (value_batch - returns_batch).pow(2),
                    (value_clipped - returns_batch).pow(2),
                ).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()
            self._record_runtime_tensor("update/surrogate_loss", surrogate_loss)
            self._record_runtime_tensor("update/value_loss", value_loss)
            self._record_runtime_tensor("ppo/surrogate_loss", surrogate_loss)
            self._record_runtime_tensor("ppo/value_loss", value_loss)

            if self.amp_enabled:
                if len(self.amp_replay) > 0:
                    policy_state, policy_next_state, _ = self.amp_replay.sample(self.amp_batch_size)
                else:
                    policy_state = obs_batch["amp_state"]
                    policy_next_state = policy_state
                amp_loss, metrics = self._amp_training_loss(policy_state, policy_next_state)
            else:
                amp_loss = torch.zeros((), device=self.device)
                metrics = {key: 0.0 for key in keys}
            self._require_finite_tensor("surrogate_loss", surrogate_loss)
            self._require_finite_tensor("value_loss", value_loss)
            self._require_finite_tensor("amp_loss", amp_loss)
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean() + amp_loss
            self._record_runtime_tensor("update/combined_loss", loss)
            self._record_runtime_tensor("ppo/combined_loss", loss)
            self._require_finite_tensor("combined AMP PPO loss", loss)
            self.optimizer.zero_grad()
            loss.backward()
            self._record_named_gradients("gradients/actor", self.policy.actor)
            self._record_named_gradients("gradients/critic", self.policy.critic)
            self._record_named_gradients("gradients/amp_discriminator", self.amp_discriminator)
            self._record_gradient_diagnostics("policy", self._amp_policy_parameters)
            self._record_gradient_diagnostics("AMP_discriminator", self._amp_discriminator_parameters)
            self._require_finite_gradients("policy", self._amp_policy_parameters)
            self._require_finite_gradients("AMP discriminator", self._amp_discriminator_parameters)
            policy_grad_norm = nn.utils.clip_grad_norm_(
                self._amp_policy_parameters, self.max_grad_norm, error_if_nonfinite=True
            )
            discriminator_grad_norm = nn.utils.clip_grad_norm_(
                self._amp_discriminator_parameters, self.max_grad_norm, error_if_nonfinite=True
            )
            self._record_runtime_tensor("optimizer/policy_grad_norm_before_clip", policy_grad_norm.detach())
            self._record_runtime_tensor(
                "optimizer/amp_discriminator_grad_norm_before_clip", discriminator_grad_norm.detach()
            )
            self._record_optimizer_state("optimizer/before_step", self.optimizer)
            self.optimizer.step()
            self._record_optimizer_state("optimizer/after_step", self.optimizer)
            self._record_named_parameters("parameters/actor/after", self.policy.actor)
            self._record_named_parameters("parameters/critic/after", self.policy.critic)
            self._record_named_parameters("parameters/amp_discriminator/after", self.amp_discriminator)
            self._require_finite_parameters("policy parameters after update", self._amp_policy_parameters)
            self._require_finite_parameters(
                "AMP discriminator parameters after update", self._amp_discriminator_parameters
            )

            mean_value_loss += float(value_loss.item())
            mean_surrogate_loss += float(surrogate_loss.item())
            mean_entropy += float(entropy_batch.mean().item())
            mean_amp_loss += float(amp_loss.item())
            for key in keys:
                self._amp_metric_sums[key] += metrics[key]
            self._amp_metric_count += 1

        updates = self.num_learning_epochs * self.num_mini_batches
        count = max(self._amp_metric_count, 1)
        self.storage.clear()
        if self.amp_enabled:
            self.amp_update_count += 1
        self._amp_rollout_step = 0
        return {
            "value_function": mean_value_loss / updates,
            "surrogate": mean_surrogate_loss / updates,
            "entropy": mean_entropy / updates,
            "amp_discriminator": mean_amp_loss / updates,
            "amp_reward": self._amp_last_reward,
            "amp_reward_std": self._amp_last_reward_std,
            **{key: value / count for key, value in self._amp_metric_sums.items()},
        }

    @classmethod
    def _require_finite_observations(cls, label: str, obs) -> None:
        components = {str(key): value for key, value in obs.items() if torch.is_tensor(value)}
        bad = {name: value for name, value in components.items() if not bool(torch.isfinite(value).all())}
        if bad:
            details = cls._nonfinite_component_report(bad)
            raise FloatingPointError(f"{label} contain non-finite values; {details}")

    def _begin_runtime_diagnostics(self) -> None:
        if not self._amp_diagnostics_enabled:
            return
        self._amp_runtime_diagnostics = {}
        self._amp_gradient_diagnostics = {}
        self._amp_rollout_step = 0
        self._amp_last_action = None

    def _record_observation_diagnostics(self, prefix: str, obs) -> None:
        if not self._amp_diagnostics_enabled or not isinstance(obs, Mapping):
            return
        for key, value in obs.items():
            if torch.is_tensor(value):
                self._record_runtime_tensor(f"{prefix}/{key}", value)

    def _record_observation_term_diagnostics(self, env, obs) -> None:
        """Split concatenated IsaacLab observations back into their source terms."""

        if not self._amp_diagnostics_enabled or not isinstance(obs, Mapping):
            return
        manager = getattr(getattr(env, "unwrapped", env), "observation_manager", None)
        buffer = getattr(manager, "_obs_buffer", None)
        if manager is None or not isinstance(buffer, Mapping):
            return
        term_names_by_group = getattr(manager, "_group_obs_term_names", {})
        term_dims_by_group = getattr(manager, "_group_obs_term_dim", {})
        concatenate_by_group = getattr(manager, "_group_obs_concatenate", {})
        concatenate_dim_by_group = getattr(manager, "_group_obs_concatenate_dim", {})

        for group_name, group_obs in obs.items():
            if not torch.is_tensor(group_obs):
                continue
            names = term_names_by_group.get(group_name)
            dims = term_dims_by_group.get(group_name)
            if not names or not dims or group_name not in buffer:
                continue
            group_buffer = buffer[group_name]
            if not concatenate_by_group.get(group_name, True):
                if not isinstance(group_buffer, Mapping):
                    continue
                for term_name in names:
                    term_value = group_buffer.get(term_name)
                    if torch.is_tensor(term_value):
                        self._record_runtime_tensor(
                            f"observation_terms/{group_name}/{term_name}", term_value
                        )
                continue
            if not torch.is_tensor(group_buffer) or group_buffer.shape[0] != group_obs.shape[0]:
                continue

            concat_dim = int(concatenate_dim_by_group.get(group_name, 1))
            sample = group_buffer[0]
            sample_dim = concat_dim - 1 if concat_dim >= 0 else sample.ndim + concat_dim
            if sample_dim < 0 or sample_dim >= sample.ndim:
                continue
            tensor_dim = sample_dim + 1
            start = 0
            for term_name, term_dims in zip(names, dims):
                if sample_dim >= len(term_dims):
                    break
                length = int(term_dims[sample_dim])
                term_value = group_buffer.narrow(tensor_dim, start, length)
                self._record_runtime_tensor(
                    f"observation_terms/{group_name}/{term_name}", term_value
                )
                start += length

    def _record_named_parameters(self, prefix: str, module: nn.Module) -> None:
        if not self._amp_diagnostics_enabled:
            return
        for name, parameter in module.named_parameters():
            self._record_runtime_tensor(f"{prefix}/{name}", parameter.detach())

    def _record_named_gradients(self, prefix: str, module: nn.Module) -> None:
        if not self._amp_diagnostics_enabled:
            return
        for name, parameter in module.named_parameters():
            if parameter.grad is not None:
                self._record_runtime_tensor(f"{prefix}/{name}", parameter.grad.detach())

    def _record_optimizer_state(self, prefix: str, optimizer: torch.optim.Optimizer) -> None:
        if not self._amp_diagnostics_enabled:
            return
        self._record_runtime_tensor(
            "optimizer/learning_rate",
            torch.tensor([self.learning_rate], device=self.device, dtype=torch.float32),
        )
        names_by_parameter_id = {
            id(parameter): f"actor_critic/{name}" for name, parameter in self.policy.named_parameters()
        }
        names_by_parameter_id.update(
            {id(parameter): f"amp_discriminator/{name}" for name, parameter in self.amp_discriminator.named_parameters()}
        )
        for group_index, group in enumerate(optimizer.param_groups):
            for parameter_index, parameter in enumerate(group["params"]):
                state = optimizer.state.get(parameter, {})
                parameter_name = names_by_parameter_id.get(
                    id(parameter), f"group_{group_index}/parameter_{parameter_index}"
                )
                for state_name, state_value in state.items():
                    if torch.is_tensor(state_value):
                        self._record_runtime_tensor(
                            f"{prefix}/{parameter_name}/{state_name}", state_value.detach()
                        )
                    elif isinstance(state_value, Real) and not isinstance(state_value, bool):
                        self._record_runtime_tensor(
                            f"{prefix}/{parameter_name}/{state_name}",
                            torch.tensor([float(state_value)], device=self.device, dtype=torch.float32),
                        )

    def _record_extra_diagnostics(self, extras) -> None:
        if not self._amp_diagnostics_enabled or not isinstance(extras, Mapping):
            return
        for group_name in ("log", "episode"):
            group = extras.get(group_name)
            if not isinstance(group, Mapping):
                continue
            for key, value in group.items():
                if torch.is_tensor(value):
                    tensor = value
                elif isinstance(value, Real) and not isinstance(value, bool):
                    tensor = torch.as_tensor(value, device=self.device, dtype=torch.float32)
                else:
                    continue
                self._record_runtime_tensor(f"reward_terms/{key}", tensor)

    def record_environment_step_trace(self, env, raw_actions, obs, rewards, dones, extras) -> None:
        """Record action-manager and environment outputs before rsl_rl check_nan runs."""

        if not self._amp_diagnostics_enabled:
            return
        self._record_runtime_tensor("environment_step/raw_action", raw_actions)
        if isinstance(obs, Mapping):
            self._record_observation_term_diagnostics(env, obs)
            self._record_observation_diagnostics("environment_step_observations", obs)
        self._record_runtime_tensor("environment_step/rewards", rewards)
        self._record_runtime_tensor("environment_step/dones", dones)

        base_env = getattr(env, "unwrapped", env)
        action_manager = getattr(base_env, "action_manager", None)
        if action_manager is not None:
            manager_action = getattr(action_manager, "action", None)
            if torch.is_tensor(manager_action):
                self._record_runtime_tensor("environment_step/action_manager_action", manager_action)
            processed = getattr(action_manager, "processed_actions", None)
            if torch.is_tensor(processed):
                self._record_runtime_tensor("environment_step/processed_action", processed)
            for term_name in getattr(action_manager, "active_terms", []):
                try:
                    term = action_manager.get_term(term_name)
                    term_processed = getattr(term, "processed_actions", None)
                    if torch.is_tensor(term_processed):
                        self._record_runtime_tensor(
                            f"environment_extras/processed_action/{term_name}", term_processed
                        )
                except Exception:
                    continue
        if isinstance(extras, Mapping):
            action_trace = extras.get("action_trace")
            if isinstance(action_trace, Mapping):
                for key, value in action_trace.items():
                    if torch.is_tensor(value):
                        self._record_runtime_tensor(f"environment_extras/{key}", value)

    @staticmethod
    def _summarize_tensor(value: torch.Tensor) -> dict[str, Any]:
        tensor = value.detach()
        # Avoid a full float64 copy for every rollout tensor. Detailed values are
        # captured only by the collector when a threshold or non-finite value is hit.
        numeric = tensor if (tensor.is_floating_point() or tensor.is_complex()) else tensor.to(dtype=torch.float32)
        finite = torch.isfinite(numeric)
        flat = numeric.reshape(-1)
        finite_flat = flat[finite.reshape(-1)]
        finite_count = int(finite_flat.numel())
        total_count = int(flat.numel())
        summary: dict[str, Any] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "numel": total_count,
            "finite": bool(finite.all().item()),
            "finite_count": finite_count,
            "nonfinite_count": total_count - finite_count,
            "nan_count": int(torch.isnan(numeric).sum().item()),
            "posinf_count": int(torch.isposinf(numeric).sum().item()),
            "neginf_count": int(torch.isneginf(numeric).sum().item()),
            "min": float(finite_flat.min().item()) if finite_count else None,
            "max": float(finite_flat.max().item()) if finite_count else None,
            "mean": float(finite_flat.mean().item()) if finite_count else None,
            "abs_max": float(finite_flat.abs().max().item()) if finite_count else None,
            "env_count": int(tensor.shape[0]) if tensor.ndim > 0 else 0,
            "bad_env_indices": [],
            "top_abs_envs": [],
        }
        if tensor.ndim == 0 or tensor.shape[0] == 0:
            return summary
        env_count = int(tensor.shape[0])
        env_values = numeric.reshape(env_count, -1)
        env_finite = finite.reshape(env_count, -1)
        bad_env = (~env_finite).any(dim=1)
        summary["bad_env_indices"] = torch.nonzero(bad_env, as_tuple=False).reshape(-1)[:16].cpu().tolist()
        finite_abs = torch.where(env_finite, env_values.abs(), torch.zeros_like(env_values))
        env_abs_max = finite_abs.amax(dim=1)
        top_count = min(8, env_count)
        top_values, top_indices = torch.topk(env_abs_max, k=top_count, largest=True, sorted=True)
        summary["top_abs_envs"] = [
            {"env_index": int(index), "abs_max": float(abs_value)}
            for index, abs_value in zip(top_indices.cpu().tolist(), top_values.cpu().tolist())
        ]
        return summary

    def _record_runtime_tensor(self, label: str, value: torch.Tensor) -> None:
        if not self._amp_diagnostics_enabled or not torch.is_tensor(value):
            return
        summary = self._summarize_tensor(value)
        record = self._amp_runtime_diagnostics.setdefault(
            label,
            {
                "calls": 0,
                "finite": True,
                "finite_count": 0,
                "nonfinite_count": 0,
                "nan_count": 0,
                "posinf_count": 0,
                "neginf_count": 0,
                "finite_mean_sum": 0.0,
                "min": None,
                "max": None,
                "abs_max": None,
                "env_count": summary["env_count"],
                "bad_env_indices": [],
                "top_abs_envs": [],
                "first_nonfinite": None,
                "mean_overflow": False,
            },
        )
        record["calls"] += 1
        record["finite"] = bool(record["finite"] and summary["finite"])
        for key in ("finite_count", "nonfinite_count", "nan_count", "posinf_count", "neginf_count"):
            record[key] += summary[key]
        if summary["mean"] is not None:
            mean_sum = record["finite_mean_sum"] + summary["mean"] * summary["finite_count"]
            if math.isfinite(mean_sum):
                record["finite_mean_sum"] = mean_sum
            else:
                record["mean_overflow"] = True
        for key in ("min", "max", "abs_max"):
            value_float = summary[key]
            if value_float is None:
                continue
            if key == "min":
                record[key] = value_float if record[key] is None else min(record[key], value_float)
            else:
                record[key] = value_float if record[key] is None else max(record[key], value_float)
        record["env_count"] = max(record["env_count"], summary["env_count"])
        if not summary["finite"] and record["first_nonfinite"] is None:
            record["first_nonfinite"] = summary
        record["bad_env_indices"] = sorted(
            set(record["bad_env_indices"]) | set(summary["bad_env_indices"])
        )[:16]
        record["top_abs_envs"] = summary["top_abs_envs"]
        self._amp_diagnostic_collector.record(label, value)

    def _record_gradient_diagnostics(self, label: str, parameters: list[torch.nn.Parameter]) -> None:
        if not self._amp_diagnostics_enabled:
            return
        finite_count = 0
        nonfinite_count = 0
        element_count = 0
        parameter_count = 0
        sum_sq = 0.0
        max_abs = 0.0
        max_parameter_index = -1
        bad_parameter_indices: list[int] = []
        for index, parameter in enumerate(parameters):
            if parameter.grad is None:
                continue
            parameter_count += 1
            gradient = parameter.grad.detach().to(dtype=torch.float64).reshape(-1)
            finite = torch.isfinite(gradient)
            element_count += int(gradient.numel())
            finite_count += int(finite.sum().item())
            nonfinite_count += int((~finite).sum().item())
            if not bool(finite.all()):
                bad_parameter_indices.append(index)
            finite_gradient = gradient[finite]
            if finite_gradient.numel() == 0:
                continue
            local_abs_max = float(finite_gradient.abs().max().item())
            if local_abs_max > max_abs:
                max_abs = local_abs_max
                max_parameter_index = index
            sum_sq += float(torch.square(finite_gradient).sum().item())
        previous = self._amp_gradient_diagnostics.get(label)
        current_l2 = sum_sq**0.5 if sum_sq < float("inf") else None
        if previous is None:
            previous = {
                "calls": 0,
                "finite": True,
                "gradient_elements": 0,
                "finite_count": 0,
                "nonfinite_count": 0,
                "bad_parameter_indices": [],
                "max_abs": 0.0,
                "l2_norm_max": None,
                "max_parameter_index": -1,
                "parameter_count": 0,
            }
            self._amp_gradient_diagnostics[label] = previous
        previous["calls"] += 1
        previous["finite"] = bool(previous["finite"] and nonfinite_count == 0)
        previous["gradient_elements"] += element_count
        previous["finite_count"] += finite_count
        previous["nonfinite_count"] += nonfinite_count
        previous["parameter_count"] = max(previous["parameter_count"], parameter_count)
        previous["bad_parameter_indices"] = sorted(
            set(previous["bad_parameter_indices"]) | set(bad_parameter_indices)
        )[:32]
        if max_abs >= previous["max_abs"]:
            previous["max_abs"] = max_abs
            previous["max_parameter_index"] = max_parameter_index
        if current_l2 is not None:
            if previous["l2_norm_max"] is None:
                previous["l2_norm_max"] = current_l2
            else:
                previous["l2_norm_max"] = max(previous["l2_norm_max"], current_l2)
            self._record_runtime_tensor(
                f"gradients/{label}/l2_norm", torch.tensor([current_l2], device=self.device, dtype=torch.float64)
            )
        self._record_runtime_tensor(
            f"gradients/{label}/max_abs", torch.tensor([max_abs], device=self.device, dtype=torch.float64)
        )
        if current_l2 is not None and current_l2 > self._amp_gradient_norm_threshold:
            self._amp_diagnostic_collector.raise_event(
                label=f"gradients/{label}/l2_norm",
                classification="gradient_norm_overflow",
                observed_value=current_l2,
                summary=previous,
                metadata={
                    "threshold": self._amp_gradient_norm_threshold,
                    "update_batch": self._amp_last_failure_context.get("update_batch"),
                },
            )

    def runtime_diagnostic_snapshot(self) -> dict[str, dict[str, Any]]:
        snapshot: dict[str, dict[str, Any]] = {}
        if not self._amp_diagnostics_enabled:
            return snapshot
        for label, record in self._amp_runtime_diagnostics.items():
            item = {key: value for key, value in record.items() if key != "finite_mean_sum"}
            item["mean"] = (
                record["finite_mean_sum"] / record["finite_count"]
                if record["finite_count"] and not record["mean_overflow"]
                else None
            )
            snapshot[label] = item
        for label, record in self._amp_gradient_diagnostics.items():
            snapshot[f"gradients/{label}"] = dict(record)
        return snapshot

    def runtime_diagnostic_scalars(self) -> dict[str, float]:
        scalars: dict[str, float] = {}
        for label, summary in self.runtime_diagnostic_snapshot().items():
            for metric in ("min", "max", "mean", "abs_max", "max_abs", "nonfinite_count", "l2_norm_max"):
                value = summary.get(metric)
                if value is None:
                    continue
                scalars[f"{label}/{metric}"] = float(value)
        scalars.update(self._amp_diagnostic_collector.scalars())
        return scalars

    def runtime_anomaly_snapshot(self) -> dict[str, Any]:
        return self._amp_diagnostic_collector.snapshot()

    @classmethod
    def _require_finite_tensor(cls, label: str, value: torch.Tensor) -> None:
        if not bool(torch.isfinite(value).all()):
            details = cls._nonfinite_component_report({label: value})
            raise FloatingPointError(f"{label} contains non-finite values; {details}")

    @staticmethod
    def _require_finite_gradients(label: str, parameters: list[torch.nn.Parameter]) -> None:
        bad = [
            index
            for index, parameter in enumerate(parameters)
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
        ]
        if bad:
            raise FloatingPointError(f"{label} gradients contain non-finite values at parameter indices {bad}")

    @staticmethod
    def _require_finite_parameters(label: str, parameters: list[torch.nn.Parameter]) -> None:
        bad = [index for index, parameter in enumerate(parameters) if not bool(torch.isfinite(parameter).all())]
        if bad:
            raise FloatingPointError(f"{label} parameters contain non-finite values at indices {bad}")

    @staticmethod
    def _nonfinite_component_report(components: dict[str, torch.Tensor]) -> str:
        reports: list[str] = []
        for name, value in components.items():
            finite = torch.isfinite(value)
            if bool(finite.all()):
                continue
            flat = value.detach().reshape(-1)
            finite_flat = flat[finite.reshape(-1)]
            bad_count = int((~finite.reshape(-1)).sum().item())
            nan_count = int(torch.isnan(flat).sum().item())
            posinf_count = int(torch.isposinf(flat).sum().item())
            neginf_count = int(torch.isneginf(flat).sum().item())
            if finite_flat.numel() > 0:
                finite_range = (
                    f"finite_min={float(finite_flat.min().item()):.6g},"
                    f"finite_max={float(finite_flat.max().item()):.6g}"
                )
            else:
                finite_range = "finite_range=empty"
            reports.append(
                f"{name}(shape={tuple(value.shape)}, bad={bad_count}/{flat.numel()}, "
                f"nan={nan_count}, +inf={posinf_count}, -inf={neginf_count}, {finite_range})"
            )
        return "; ".join(reports) if reports else "no non-finite component identified"

    def reset_amp_normalizer(self) -> None:
        self.amp_normalizer.reset_reference()

    def reset_amp_optimizer_state(self) -> None:
        amp_parameter_ids = {id(parameter) for parameter in self._amp_discriminator_parameters}
        for parameter in list(self.optimizer.state):
            if id(parameter) in amp_parameter_ids:
                self.optimizer.state.pop(parameter, None)

    def reset_amp_replay(self) -> None:
        self.amp_replay.clear()

    def amp_state_dict(self) -> dict[str, Any]:
        return {
            "amp_state_contract": "dof_pos+base_lin_vel+base_ang_vel+dof_vel+base_height",
            "amp_state_dim": AMP_STATE_DIM,
            "amp_discriminator_state_dict": self.amp_discriminator.state_dict(),
            "amp_normalizer_state_dict": self.amp_normalizer.state_dict(),
            "amp_replay_state_dict": self.amp_replay.state_dict(),
            "amp_update_count": self.amp_update_count,
            "amp_manifest_sha256": self.amp_manifest_sha256,
        }

    def load_amp_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("amp_manifest_sha256") != self.amp_manifest_sha256:
            raise ValueError("AMP manifest hash does not match checkpoint")
        if int(state.get("amp_state_dim", 0)) != AMP_STATE_DIM:
            raise ValueError("AMP checkpoint state width is not 31")
        self.amp_discriminator.load_state_dict(state["amp_discriminator_state_dict"])
        self.amp_normalizer.load_state_dict(state["amp_normalizer_state_dict"])
        replay_state = state.get("amp_replay_state_dict")
        if replay_state is not None:
            self.amp_replay.load_state_dict(replay_state)
        else:
            self.amp_replay.clear()
        self.amp_update_count = int(state.get("amp_update_count", 0))


class AMPMLPOnPolicyRunner(OnPolicyRunner):
    """rsl_rl runner that persists the pure-MLP AMP state contract."""

    alg: AMPMLPPPO

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        self._install_environment_step_trace()

    def _install_environment_step_trace(self) -> None:
        if getattr(self.env, "_gogo_amp_mlp_step_trace_installed", False):
            return
        original_step = self.env.step
        algorithm = self.alg

        def traced_step(actions):
            result = original_step(actions)
            try:
                obs, rewards, dones, extras = result
                algorithm.record_environment_step_trace(self.env, actions, obs, rewards, dones, extras)
            except NumericalAnomalyError:
                raise
            except Exception as exc:
                print(f"[WARN] AMP environment step diagnostics unavailable: {exc}", flush=True)
            return result

        self.env.step = traced_step
        self.env._gogo_amp_mlp_step_trace_installed = True

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        super().log(locs, width=width, pad=pad)
        self._write_diagnostic_snapshot(locs["it"])

    def _diagnostic_payload(self) -> dict[str, Any]:
        algorithm = getattr(self, "alg", None)
        snapshot_fn = getattr(algorithm, "runtime_diagnostic_snapshot", None)
        scalar_fn = getattr(algorithm, "runtime_diagnostic_scalars", None)
        anomaly_fn = getattr(algorithm, "runtime_anomaly_snapshot", None)
        snapshot = snapshot_fn() if callable(snapshot_fn) else {}
        scalars = scalar_fn() if callable(scalar_fn) else {}
        anomaly = anomaly_fn() if callable(anomaly_fn) else {}
        return {"diagnostics": snapshot, "diagnostic_scalars": scalars, "anomaly": anomaly}

    @staticmethod
    def _infer_root_cause(event: Mapping[str, Any], diagnostics: Mapping[str, Any]) -> dict[str, Any]:
        """Turn the first low-level anomaly into an actionable diagnosis.

        The final ``clip_grad_norm_`` exception is usually only a downstream
        symptom.  Prefer the earliest MLP-path evidence: action-history
        feedback, actor output, critic/return growth, or AMP-only failure.
        """

        label = str(event.get("label", ""))
        classification = str(event.get("classification", ""))
        summary = event.get("summary") if isinstance(event.get("summary"), Mapping) else {}
        observed_action = summary.get("abs_max")

        def record_abs_max(*labels: str) -> tuple[str | None, float | None]:
            for candidate in labels:
                record = diagnostics.get(candidate)
                if isinstance(record, Mapping):
                    value = record.get("abs_max")
                    if value is not None:
                        return candidate, float(value)
            return None, None

        action_obs_label, action_obs_max = record_abs_max(
            "observation_terms/policy/actions",
            "observation_terms/critic/actions",
        )
        actor_label, actor_max = record_abs_max(
            "mlp/actor/action_sample",
            "policy_action",
        )
        joint_vel_label, joint_vel_max = record_abs_max(
            "observation_terms/policy/joint_vel",
            "observation_terms/critic/joint_vel",
        )
        base_ang_vel_label, base_ang_vel_max = record_abs_max(
            "observation_terms/policy/base_ang_vel",
            "observation_terms/critic/base_ang_vel",
        )
        value_label, value_max = record_abs_max("ppo/value_loss", "update/value_loss")
        return_label, return_max = record_abs_max(
            "update/returns",
            "update/rollout_returns",
        )

        evidence = {
            "event_label": label,
            "event_classification": classification,
            "event_abs_max": observed_action,
            "action_observation": {"label": action_obs_label, "abs_max": action_obs_max},
            "actor_output": {"label": actor_label, "abs_max": actor_max},
            "joint_velocity": {"label": joint_vel_label, "abs_max": joint_vel_max},
            "base_angular_velocity": {"label": base_ang_vel_label, "abs_max": base_ang_vel_max},
            "value_loss": {"label": value_label, "abs_max": value_max},
            "returns": {"label": return_label, "abs_max": return_max},
        }

        if classification == "gradient_norm_overflow" or label.startswith("gradients/"):
            return {
                "category": "policy_or_discriminator_gradient_explosion",
                "confidence": "high",
                "summary": "梯度范数先超过阈值；需要结合前面的 actor/value/action 记录判断上游来源。",
                "evidence": evidence,
                "recommended_fix": [
                    "先检查 action observation、critic value、returns 和 per-layer gradient，而不是直接提高梯度裁剪阈值。",
                    "只有在上游输入和 value/return 正常时，才考虑调整 PPO 学习率或梯度裁剪。",
                ],
            }

        if "amp" in label.lower() and "mlp" not in label.lower():
            return {
                "category": "amp_discriminator_path",
                "confidence": "medium",
                "summary": "异常首先出现在 AMP 判别器路径，不能归因于策略 MLP。",
                "evidence": evidence,
                "recommended_fix": [
                    "检查 AMP state、normalizer、expert/policy logits、判别器梯度和 replay 样本。",
                ],
            }

        if (
            action_obs_max is not None
            and actor_max is not None
            and action_obs_max >= 4.0
            and actor_max >= action_obs_max
            and ("action" in label.lower() or classification in {"threshold_exceeded", "nonfinite_tensor"})
        ):
            return {
                "category": "raw_action_feedback_amplification",
                "confidence": "high",
                "summary": (
                    "策略观测中的 last_action 已经异常放大，随后 actor 输出继续放大；"
                    "joint velocity/base angular velocity 的增长是后果，最终才表现为 value/gradient 爆炸。"
                ),
                "evidence": evidence,
                "recommended_fix": [
                    "将策略和 critic 的 last_action 观测限制在明确的归一化范围内，并记录裁剪前后数值。",
                    "为 action manager 的 processed joint-position target 设置与机器人关节范围一致的硬边界。",
                    "不要把 AMP discriminator 的学习率或权重当作这个 MLP action-feedback 根因的修复。",
                ],
            }

        if value_max is not None and return_max is not None and value_max > 1.0e6:
            return {
                "category": "critic_return_explosion",
                "confidence": "high",
                "summary": "returns/value loss 先发生数量级爆炸，策略梯度异常是下游结果。",
                "evidence": evidence,
                "recommended_fix": [
                    "检查奖励、终止状态、bootstrap next value 和动作导致的物理状态是否异常。",
                ],
            }

        return {
            "category": "unclassified_numerical_anomaly",
            "confidence": "low",
            "summary": "已保存足够的 MLP 前向、环境、PPO、梯度和优化器证据，需要继续按时间顺序对比 ring buffer。",
            "evidence": evidence,
            "recommended_fix": [
                "优先查看 anomaly.json 中 first_anomaly 和 trace.ring_buffer 的前后事件。",
            ],
        }

    def _write_diagnostic_snapshot(self, iteration: int) -> None:
        log_dir = getattr(self, "log_dir", None)
        if not log_dir or getattr(self, "disable_logs", False):
            return
        payload = {"iteration": int(iteration), **self._diagnostic_payload()}
        output_dir = Path(log_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "diagnostics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, allow_nan=False) + "\n")
        action_labels = {
            "policy_action",
            "policy_action_delta",
            "mlp/actor/action_sample",
            "environment_step/raw_action",
            "environment_step/action_manager_action",
            "environment_step/processed_action",
        }
        action_payload = {
            "iteration": int(iteration),
            "actions": {
                label: summary
                for label, summary in payload["diagnostics"].items()
                if label in action_labels
            },
        }
        with (output_dir / "action_trace.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(action_payload, allow_nan=False) + "\n")
        writer = getattr(self, "writer", None)
        if writer is not None:
            for key, value in payload["diagnostic_scalars"].items():
                writer.add_scalar(f"Diagnostics/{key}", value, int(iteration))
            writer.flush()

    def learn(self, *args: Any, **kwargs: Any):
        try:
            return super().learn(*args, **kwargs)
        except Exception as exc:
            self._write_failure_report(exc)
            raise

    def _write_anomaly_report(self, exc: NumericalAnomalyError) -> Path | None:
        log_dir = getattr(self, "log_dir", None)
        if not log_dir:
            return None
        output_dir = Path(log_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        algorithm = getattr(self, "alg", None)
        anomaly_snapshot = self._diagnostic_payload().get("anomaly", {})
        diagnostic_snapshot = self._diagnostic_payload().get("diagnostics", {})
        event = dict(exc.event)
        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "iteration": int(getattr(self, "current_learning_iteration", -1)),
            "learning_rate": float(getattr(algorithm, "learning_rate", 0.0)),
            **event,
            "context": dict(getattr(algorithm, "_amp_last_failure_context", {}) or {}),
            "trace": anomaly_snapshot,
            "root_cause": self._infer_root_cause(event, diagnostic_snapshot),
        }
        target = output_dir / "anomaly.json"
        temporary = output_dir / f".anomaly.json.{os.getpid()}.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, target)
        print(f"[ANOMALY] First numerical anomaly written to: {target}", flush=True)
        return target

    def _write_failure_report(self, exc: BaseException) -> Path:
        log_dir = getattr(self, "log_dir", None)
        if not log_dir:
            return Path("failure.json")
        output_dir = Path(log_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        traceback_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        learning_rate = float(getattr(getattr(self, "alg", None), "learning_rate", 0.0))
        context = getattr(self, "_amp_last_failure_context", None)
        if context is None:
            context = getattr(getattr(self, "alg", None), "_amp_last_failure_context", {})
        anomaly_path = self._write_anomaly_report(exc) if isinstance(exc, NumericalAnomalyError) else None
        diagnostic_payload = self._diagnostic_payload()
        anomaly_event = diagnostic_payload.get("anomaly", {}).get("first_anomaly")
        if not isinstance(anomaly_event, Mapping):
            anomaly_event = {
                "label": "training_failure",
                "classification": type(exc).__name__,
                "summary": {},
            }
        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "iteration": int(getattr(self, "current_learning_iteration", -1)),
            "learning_rate": learning_rate,
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "traceback": traceback_text,
            "context": dict(context),
            "anomaly_path": str(anomaly_path) if anomaly_path is not None else None,
            "root_cause": self._infer_root_cause(anomaly_event, diagnostic_payload["diagnostics"]),
            **diagnostic_payload,
        }
        report_path = output_dir / "failure.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (output_dir / "failure.log").write_text(traceback_text, encoding="utf-8")
        writer = getattr(self, "writer", None)
        if writer is not None and not getattr(self, "disable_logs", False):
            writer.add_scalar("Failure/active", 1.0, report["iteration"])
            writer.add_scalar("Failure/iteration", float(report["iteration"]), report["iteration"])
            writer.flush()
        print(f"[FAILURE] AMP training report written to: {report_path}", flush=True)
        self._write_diagnostic_snapshot(report["iteration"])
        return report_path

    def save(self, path: str, infos=None):
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
            "amp_state": self.alg.amp_state_dict(),
        }
        torch.save(saved_dict, path)
        if getattr(self, "logger_type", None) in ["neptune", "wandb"] and not getattr(self, "disable_logs", False):
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        amp_state = loaded_dict.get("amp_state")
        if amp_state is None:
            raise ValueError("checkpoint does not contain pure-MLP AMP state")
        self.alg.load_amp_state_dict(amp_state)
        if load_optimizer and resumed_training:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict.get("infos")
