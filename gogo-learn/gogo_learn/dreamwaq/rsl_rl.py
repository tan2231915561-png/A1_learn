"""把 DreamWaQ 的 CENet/AdaBoot 训练接入开源 RSL-RL PPO。"""

from __future__ import annotations

from collections import deque
from math import isfinite
from typing import Any

import torch
import torch.nn as nn

try:
    from rsl_rl.algorithms import PPO
except ModuleNotFoundError as exc:  # pragma: no cover - only available in IsaacLab runtime.
    raise ModuleNotFoundError("DreamWaQPPO must be imported inside the IsaacLab/RSL-RL Python environment") from exc

from .model import DreamWaQActorCritic, adaboot_probability
from .storage import DreamWaQRolloutStorage
from .training_diagnostics import fast_diagnostics_enabled, tensors_are_finite


class DreamWaQPPO(PPO):
    """PPO with DreamWaQ CENet auxiliary losses and AdaBoot."""

    policy: DreamWaQActorCritic

    def __init__(
        self,
        *args: Any,
        min_learning_rate: float = 1.0e-5,
        max_learning_rate: float = 1.0e-2,
        cenet_estimation_coef: float = 1.0,
        cenet_reconstruction_coef: float = 1.0,
        cenet_kl_beta: float = 1.0,
        cenet_reconstruction_target: str = "next",
        cenet_learning_rate: float | None = None,
        adaboot: bool = True,
        adaboot_reward_buffer_size: int = 256,
        adaboot_min_probability: float = 0.0,
        adaboot_max_probability: float = 1.0,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("share_cnn_encoders", None)
        optimizer = kwargs.pop("optimizer", "adam")
        if optimizer != "adam":
            raise ValueError(f"RSL-RL 3.0.1 DreamWaQPPO only supports optimizer='adam', got {optimizer!r}")
        super().__init__(*args, **kwargs)
        if not 0.0 < min_learning_rate <= max_learning_rate or not isfinite(max_learning_rate):
            raise ValueError("Adaptive learning rate bounds must be finite and positive, with min <= max")
        self.min_learning_rate = min_learning_rate
        self.max_learning_rate = max_learning_rate
        base_learning_rate = float(getattr(self, "learning_rate", kwargs.get("learning_rate", 1.0e-3)))
        self.cenet_learning_rate = base_learning_rate if cenet_learning_rate is None else float(cenet_learning_rate)
        self.cenet_optimizer = None
        self._cenet_parameters: list[torch.nn.Parameter] = []
        self._rl_parameters: list[torch.nn.Parameter] = []
        policy = getattr(self, "policy", None)
        if policy is not None and hasattr(policy, "cenet") and hasattr(policy, "actor"):
            actor_core = getattr(policy.actor, "actor_core", None)
            if actor_core is None:
                raise TypeError("DreamWaQ actor must expose actor_core for the split PPO/CENet optimizer contract")
            self._cenet_parameters = list(policy.cenet.parameters())
            self._rl_parameters = list(actor_core.parameters()) + list(policy.critic.parameters())
            if hasattr(policy, "std"):
                self._rl_parameters.append(policy.std)
            elif hasattr(policy, "log_std"):
                self._rl_parameters.append(policy.log_std)
            self.optimizer = torch.optim.Adam(self._rl_parameters, lr=self.learning_rate)
            self.cenet_optimizer = torch.optim.Adam(self._cenet_parameters, lr=self.cenet_learning_rate)
        self.cenet_estimation_coef = float(cenet_estimation_coef)
        self.cenet_reconstruction_coef = float(cenet_reconstruction_coef)
        self.cenet_kl_beta = float(cenet_kl_beta)
        self.cenet_reconstruction_target = str(cenet_reconstruction_target)
        if self.cenet_reconstruction_target not in {"next", "current"}:
            raise ValueError(
                "cenet_reconstruction_target must be 'next' or 'current', "
                f"got {self.cenet_reconstruction_target!r}"
            )
        self.adaboot = bool(adaboot)
        self.adaboot_min_probability = float(adaboot_min_probability)
        self.adaboot_max_probability = float(adaboot_max_probability)
        self._episode_rewards: deque[float] = deque(maxlen=int(adaboot_reward_buffer_size))
        self._running_episode_reward: torch.Tensor | None = None
        self.adaboot_probability_value = 0.0
        self.transition = DreamWaQRolloutStorage.Transition()

    def init_storage(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs,
        actions_shape: tuple[int] | list[int],
    ) -> None:
        self.storage = DreamWaQRolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            obs,
            actions_shape,
            self.device,
            cenet_actor_code_dim=(self.policy.velocity_dim + self.policy.context_dim
                                  if self.policy.actor_cenet_mode == "sample" and self.policy.detach_cenet_for_actor else 0),
        )

    def act(self, obs):
        """采集一步：选择速度来源，采样动作，并保存 PPO 所需统计量。"""

        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()

        privileged_velocity = None
        use_estimator_mask = None
        if self.adaboot:
            # 奖励越稳定，使用 CENet 估计速度的概率越高；否则暂时使用 critic 真值速度。
            probability = self._current_adaboot_probability(obs)
            self.adaboot_probability_value = probability
            privileged_velocity = self.policy.get_critic_velocity_target(obs)
            use_estimator_mask = torch.rand(privileged_velocity.shape[0], 1, device=privileged_velocity.device) < probability
        self.transition.adaboot_use_estimator_mask = (
            use_estimator_mask.detach() if use_estimator_mask is not None else None
        )

        self.transition.actions = self.policy.act(
            obs,
            privileged_velocity=privileged_velocity,
            use_estimator_mask=use_estimator_mask,
        ).detach()
        if self.storage.cenet_actor_codes is not None:
            inputs = self.policy._last_actor_input
            self.transition.cenet_actor_code = torch.cat((inputs["velocity"], inputs["context"]), dim=-1).detach()
        self.transition.values = self.policy.evaluate(obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        self.transition.observations = obs
        return self.transition.actions

    def process_env_step(self, obs, rewards, dones, extras):
        """在基类写入 rollout 前保存下一观测，供 CENet 重建目标使用。"""

        self._require_finite_observations("environment observations", obs)
        self._require_finite_tensor("environment rewards", rewards)
        self._record_episode_rewards(rewards, dones)
        self.transition.next_observations = obs
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs):
        """计算回报并在进入 PPO 更新前验证 rollout 数值。"""

        self._require_finite_observations("bootstrap observations", obs)
        super().compute_returns(obs)
        self._require_finite_tensor("rollout returns", self.storage.returns)
        self._require_finite_tensor("rollout advantages", self.storage.advantages)

    def update_critic(self) -> float:
        """Fit the value function to the current rollout for a supervised warm start."""
        parameters = list(self.policy.critic.parameters())
        mean_loss = 0.0
        batches = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for observations, _, _, _, _, returns, *_ in batches:
            self.optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(self.policy.evaluate(observations), returns)
            self._require_finite_tensor("critic warmup loss", loss)
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(parameters, self.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            mean_loss += loss.item()
        self.storage.clear()
        return mean_loss / (self.num_mini_batches * self.num_learning_epochs)

    def update(self) -> dict[str, float]:
        """使用隔离的优化器分别更新 PPO 与 CENet。"""

        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_cenet_estimation_loss = 0.0
        mean_cenet_reconstruction_loss = 0.0
        mean_cenet_kl_loss = 0.0
        mean_cenet_loss = 0.0
        mean_extra_losses: dict[str, float] = {}
        mean_rnd_loss = 0.0 if self.rnd else None
        mean_symmetry_loss = 0.0 if self.symmetry else None

        if self.policy.is_recurrent:
            raise ValueError("DreamWaQPPO currently supports feed-forward DreamWaQActorCritic only.")
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for (
            obs_batch,
            next_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            next_observation_mask_batch,
            adaboot_use_estimator_mask_batch,
            hidden_states_batch,
            masks_batch,
        ) in generator:
            num_aug = 1
            original_batch_size = obs_batch.batch_size[0]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1.0e-8)

            if self.symmetry and self.symmetry["use_data_augmentation"]:
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch,
                    actions=actions_batch,
                    env=self.symmetry["_env"],
                )
                num_aug = int(obs_batch.batch_size[0] / original_batch_size)
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            privileged_velocity = None
            use_estimator_mask = None
            if self.adaboot:
                privileged_velocity = self.policy.get_critic_velocity_target(obs_batch)
                use_estimator_mask = adaboot_use_estimator_mask_batch

            self.policy.act(
                obs_batch,
                masks=masks_batch,
                hidden_state=hidden_states_batch[0],
                privileged_velocity=privileged_velocity,
                use_estimator_mask=use_estimator_mask,
            )
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(obs_batch, masks=masks_batch, hidden_state=hidden_states_batch[1])
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            if self.desired_kl is not None and self.schedule == "adaptive":
                self._adapt_learning_rate(sigma_batch, old_sigma_batch, old_mu_batch, mu_batch)

            log_ratio = actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
            ratio = torch.exp(log_ratio)
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_clipped = None
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = None
                value_loss = (returns_batch - value_batch).pow(2).mean()

            # 标准 PPO 目标：策略裁剪损失 + value 损失 - 探索熵。
            policy_loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            extra_losses = self.extra_policy_losses(
                obs_batch=obs_batch[:original_batch_size],
                next_obs_batch=next_obs_batch[:original_batch_size],
                current_mean=mu_batch,
                current_std=sigma_batch,
                privileged_velocity=(None if privileged_velocity is None else privileged_velocity[:original_batch_size]),
                use_estimator_mask=(None if use_estimator_mask is None else use_estimator_mask[:original_batch_size]),
            )
            for name, extra_loss in extra_losses.items():
                policy_loss = policy_loss + extra_loss
                mean_extra_losses[name] = mean_extra_losses.get(name, 0.0) + float(extra_loss.detach().item())

            target_velocity = self.policy.get_critic_velocity_target(obs_batch)
            if self.cenet_reconstruction_target == "next":
                reconstruction_next_obs = next_obs_batch
                reconstruction_mask = next_observation_mask_batch
            else:
                reconstruction_next_obs = None
                reconstruction_mask = None
            cenet_losses = self.policy.cenet_loss(
                obs_batch,
                target_velocity,
                beta=self.cenet_kl_beta,
                next_obs=reconstruction_next_obs,
                reconstruction_mask=reconstruction_mask,
            )
            weighted_cenet_loss = (
                self.cenet_estimation_coef * cenet_losses["estimation"]
                + self.cenet_reconstruction_coef * cenet_losses["reconstruction"]
                + self.cenet_kl_beta * cenet_losses["kl"]
            )

            symmetry_loss = None
            if self.symmetry:
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(obs=obs_batch, actions=None, env=self.symmetry["_env"])
                    num_aug = int(obs_batch.shape[0] / original_batch_size)
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                if self.symmetry["use_mirror_loss"]:
                    policy_loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            rnd_loss = None
            if self.rnd:
                with torch.no_grad():
                    rnd_state_batch = self.rnd.get_rnd_state(obs_batch[:original_batch_size])
                    rnd_state_batch = self.rnd.state_normalizer(rnd_state_batch)
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                rnd_loss = torch.nn.MSELoss()(predicted_embedding, target_embedding)

            if self.cenet_optimizer is None:
                self.optimizer.zero_grad()
                combined_loss = policy_loss + weighted_cenet_loss
                self._require_finite_tensor("DreamWaQ combined loss", combined_loss)
                combined_loss.backward()
            else:
                self.optimizer.zero_grad()
                self.cenet_optimizer.zero_grad()
                if not bool(torch.isfinite(policy_loss).all()):
                    components = {
                        "policy_loss": policy_loss,
                        "obs_policy": obs_batch["policy"],
                        "obs_critic": obs_batch["critic"],
                        "advantages": advantages_batch,
                        "returns": returns_batch,
                        "old_actions_log_prob": old_actions_log_prob_batch,
                        "actions_log_prob": actions_log_prob_batch,
                        "log_ratio": log_ratio,
                        "ratio": ratio,
                        "surrogate": surrogate,
                        "surrogate_clipped": surrogate_clipped,
                        "value_batch": value_batch,
                        "value_losses": value_losses,
                        "entropy": entropy_batch,
                        "old_mu": old_mu_batch,
                        "old_sigma": old_sigma_batch,
                        "mu": mu_batch,
                        "sigma": sigma_batch,
                    }
                    if value_losses_clipped is not None:
                        components["value_losses_clipped"] = value_losses_clipped
                    details = self._nonfinite_component_report(components)
                    raise FloatingPointError(f"PPO loss contains non-finite values; {details}")
                self._require_finite_tensor("CENet loss", weighted_cenet_loss)
                policy_loss.backward()
                for parameter in self._cenet_parameters:
                    parameter.grad = None
                self.cenet_optimizer.zero_grad()
                weighted_cenet_loss.backward()
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            if self.cenet_optimizer is None:
                combined_parameters = list(self.policy.parameters())
                self._require_finite_gradients("DreamWaQ combined", combined_parameters)
                nn.utils.clip_grad_norm_(combined_parameters, self.max_grad_norm, error_if_nonfinite=True)
                self.optimizer.step()
                self._project_action_std()
                self._require_finite_parameters("DreamWaQ combined", combined_parameters)
            else:
                self._require_finite_gradients("PPO", self._rl_parameters)
                self._require_finite_gradients("CENet", self._cenet_parameters)
                nn.utils.clip_grad_norm_(self._rl_parameters, self.max_grad_norm, error_if_nonfinite=True)
                nn.utils.clip_grad_norm_(self._cenet_parameters, self.max_grad_norm, error_if_nonfinite=True)
                self.optimizer.step()
                self._project_action_std()
                self._require_finite_parameters("PPO", self._rl_parameters)
                self.cenet_optimizer.step()
                self._require_finite_parameters("CENet", self._cenet_parameters)
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            mean_cenet_estimation_loss += cenet_losses["estimation"].item()
            mean_cenet_reconstruction_loss += cenet_losses["reconstruction"].item()
            mean_cenet_kl_loss += cenet_losses["kl"].item()
            mean_cenet_loss += weighted_cenet_loss.item()
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_cenet_estimation_loss /= num_updates
        mean_cenet_reconstruction_loss /= num_updates
        mean_cenet_kl_loss /= num_updates
        mean_cenet_loss /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        for name in mean_extra_losses:
            mean_extra_losses[name] /= num_updates

        self.storage.clear()

        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "cenet": mean_cenet_loss,
            "cenet_estimation": mean_cenet_estimation_loss,
            "cenet_reconstruction": mean_cenet_reconstruction_loss,
            "cenet_kl": mean_cenet_kl_loss,
            "adaboot_probability": self.adaboot_probability_value,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss
        loss_dict.update(mean_extra_losses)
        return loss_dict

    def _project_action_std(self) -> None:
        """Project std after each optimizer step; AMP can add joint-specific bounds."""
        self.policy.project_action_std_()

    @staticmethod
    def _require_finite_tensor(label: str, value: torch.Tensor) -> None:
        if not bool(torch.isfinite(value).all()):
            details = DreamWaQPPO._nonfinite_component_report({label: value})
            raise FloatingPointError(f"{label} contains non-finite values; {details}")

    @staticmethod
    def _nonfinite_component_report(components: dict[str, torch.Tensor]) -> str:
        """Summarize exactly which tensors contain NaN/Inf for reproducible failure diagnosis."""

        reports: list[str] = []
        for name, value in components.items():
            if not torch.is_tensor(value):
                continue
            finite = torch.isfinite(value)
            if bool(finite.all()):
                continue
            flat = value.detach().reshape(-1)
            finite_flat = flat[finite.reshape(-1)]
            bad_count = int((~finite.reshape(-1)).sum().item())
            if finite_flat.numel() > 0:
                finite_range = (
                    f"finite_min={float(finite_flat.min().item()):.6g},"
                    f"finite_max={float(finite_flat.max().item()):.6g}"
                )
            else:
                finite_range = "finite_range=empty"
            reports.append(
                f"{name}(shape={tuple(value.shape)}, bad={bad_count}/{flat.numel()}, {finite_range})"
            )
        return "; ".join(reports) if reports else "no non-finite component identified"

    @classmethod
    def _require_finite_observations(cls, label: str, obs) -> None:
        components = {str(key): value for key, value in obs.items() if torch.is_tensor(value)}
        if fast_diagnostics_enabled() and tensors_are_finite(components.values()):
            return
        bad = {name: value for name, value in components.items() if not bool(torch.isfinite(value).all())}
        if bad:
            details = cls._nonfinite_component_report(bad)
            raise FloatingPointError(f"{label} contain non-finite values; {details}")

    @staticmethod
    def _require_finite_gradients(label: str, parameters: list[torch.nn.Parameter]) -> None:
        if fast_diagnostics_enabled() and tensors_are_finite(p.grad for p in parameters if p.grad is not None):
            return
        bad = [index for index, parameter in enumerate(parameters) if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())]
        if bad:
            raise FloatingPointError(f"{label} gradients contain non-finite values at parameter indices {bad}")

    @staticmethod
    def _require_finite_parameters(label: str, parameters: list[torch.nn.Parameter]) -> None:
        if fast_diagnostics_enabled() and tensors_are_finite(parameters):
            return
        bad = [index for index, parameter in enumerate(parameters) if not bool(torch.isfinite(parameter).all())]
        if bad:
            raise FloatingPointError(f"{label} parameters contain non-finite values at indices {bad}")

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
        """Hook for policy-only regularizers; base DreamWaQ has none."""
        del obs_batch, next_obs_batch, current_mean, current_std, privileged_velocity, use_estimator_mask
        return {}

    def _adapt_learning_rate(
        self,
        sigma_batch: torch.Tensor,
        old_sigma_batch: torch.Tensor,
        old_mu_batch: torch.Tensor,
        mu_batch: torch.Tensor,
    ) -> None:
        with torch.inference_mode():
            kl = torch.sum(
                torch.log(sigma_batch) - torch.log(old_sigma_batch)
                + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                / (2.0 * torch.square(sigma_batch))
                - 0.5,
                axis=-1,
            )
            kl_mean = torch.mean(kl)
            self._require_finite_tensor("adaptive PPO KL", kl_mean)
            if self.is_multi_gpu:
                torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                kl_mean /= self.gpu_world_size
            if self.gpu_global_rank == 0:
                if kl_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(self.min_learning_rate, self.learning_rate / 1.5)
                elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                    self.learning_rate = min(self.max_learning_rate, self.learning_rate * 1.5)
            if self.is_multi_gpu:
                lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                torch.distributed.broadcast(lr_tensor, src=0)
                self.learning_rate = lr_tensor.item()
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate

    def _record_episode_rewards(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        reward_vec = rewards.detach().reshape(-1)
        done_vec = dones.detach().reshape(-1).to(torch.bool)
        if self._running_episode_reward is None or self._running_episode_reward.numel() != reward_vec.numel():
            self._running_episode_reward = torch.zeros_like(reward_vec)
        self._running_episode_reward += reward_vec
        if done_vec.any():
            completed = self._running_episode_reward[done_vec]
            self._episode_rewards.extend(float(value) for value in completed.detach().cpu())
            self._running_episode_reward[done_vec] = 0.0

    def _current_adaboot_probability(self, obs) -> float:
        del obs
        if not self.adaboot:
            return 0.0
        if len(self._episode_rewards) < 2:
            probability = 0.0
        else:
            rewards = torch.tensor(list(self._episode_rewards), device=self.device)
            probability = float(adaboot_probability(rewards).item())
        return max(self.adaboot_min_probability, min(self.adaboot_max_probability, probability))
