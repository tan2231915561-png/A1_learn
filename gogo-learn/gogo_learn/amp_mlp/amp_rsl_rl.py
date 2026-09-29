from __future__ import annotations

import hashlib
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        if self._amp_current_state is None:
            raise RuntimeError("AMP act() must be called before process_env_step()")
        current_state = self._amp_current_state
        next_state = self._terminal_corrected_next_state(obs, dones, extras)
        disc_reward = self.amp_discriminator.reward(
            current_state,
            next_state,
            self.amp_normalizer,
            amp_reward_coef=self.amp_reward_coef,
            time_step=self.amp_time_step,
        )
        task_reward = rewards.detach().clone().reshape(disc_reward.shape)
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
        self._amp_last_reward = float(disc_reward.mean().item())
        self._amp_last_reward_std = float(disc_reward.std(unbiased=False).item())
        self.amp_replay.insert(
            current_state,
            next_state,
            torch.zeros(current_state.shape[0], dtype=torch.long, device=self.device),
        )
        super().process_env_step(obs, final_reward, dones, extras)
        self._amp_current_state = None

    def _amp_training_loss(
        self,
        policy_state: torch.Tensor,
        policy_next_state: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        policy_state = policy_state.detach()
        policy_next_state = policy_next_state.detach()
        expert_state, expert_next_state = self.amp_dataset.sample_random(policy_state.shape[0])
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
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (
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
        ) in generator:
            del hid_states_batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)
            self.policy.act(obs_batch, masks=masks_batch)
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(obs_batch, masks=masks_batch)
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std
            entropy_batch = self.policy.entropy
            self._adapt_learning_rate(sigma_batch, old_sigma_batch, mu_batch, old_mu_batch)

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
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

            if len(self.amp_replay) > 0:
                policy_state, policy_next_state, _ = self.amp_replay.sample(self.amp_batch_size)
            else:
                policy_state = obs_batch["amp_state"]
                policy_next_state = policy_state
            amp_loss, metrics = self._amp_training_loss(policy_state, policy_next_state)
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean() + amp_loss
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self._amp_policy_parameters, self.max_grad_norm)
            self.optimizer.step()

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
        self.amp_update_count += 1
        return {
            "value_function": mean_value_loss / updates,
            "surrogate": mean_surrogate_loss / updates,
            "entropy": mean_entropy / updates,
            "amp_discriminator": mean_amp_loss / updates,
            "amp_reward": self._amp_last_reward,
            "amp_reward_std": self._amp_last_reward_std,
            **{key: value / count for key, value in self._amp_metric_sums.items()},
        }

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
