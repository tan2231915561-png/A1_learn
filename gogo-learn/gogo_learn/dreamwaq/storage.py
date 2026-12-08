from __future__ import annotations

import torch
from tensordict import TensorDict

from rsl_rl.storage import RolloutStorage


class DreamWaQRolloutStorage(RolloutStorage):
    """Rollout storage that keeps next observations for CENet reconstruction."""

    class Transition(RolloutStorage.Transition):
        def __init__(self) -> None:
            super().__init__()
            self.next_observations: TensorDict | None = None
            self.next_observation_mask: torch.Tensor | None = None
            self.adaboot_use_estimator_mask: torch.Tensor | None = None
            self.cenet_actor_code: torch.Tensor | None = None

        def clear(self) -> None:
            self.__init__()

    def __init__(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int] | list[int],
        device: str = "cpu",
        cenet_actor_code_dim: int = 0,
    ) -> None:
        super().__init__(training_type, num_envs, num_transitions_per_env, obs, actions_shape, device)
        self.next_observations = TensorDict(
            {key: torch.zeros(num_transitions_per_env, *value.shape, device=device) for key, value in obs.items()},
            batch_size=[num_transitions_per_env, num_envs],
            device=self.device,
        )
        self.next_observation_mask = torch.zeros(num_transitions_per_env, num_envs, 1, dtype=torch.bool, device=device)
        self.adaboot_use_estimator_mask = torch.zeros(num_transitions_per_env, num_envs, 1, dtype=torch.bool, device=device)
        self.cenet_actor_codes = (torch.zeros(num_transitions_per_env, num_envs, cenet_actor_code_dim, device=device)
                                  if cenet_actor_code_dim else None)

    def add_transitions(self, transition: Transition) -> None:
        if self.cenet_actor_codes is not None and transition.cenet_actor_code is None:
            raise ValueError("sampled rollout is missing its actor encoding")
        super().add_transitions(transition)
        step = self.step - 1
        if self.cenet_actor_codes is not None:
            self.cenet_actor_codes[step].copy_(transition.cenet_actor_code)
        if transition.next_observations is None:
            self.next_observations[step].copy_(transition.observations)
        else:
            self.next_observations[step].copy_(transition.next_observations)
        if transition.next_observation_mask is None:
            self.next_observation_mask[step].copy_((~transition.dones.view(-1, 1).to(dtype=torch.bool)))
        else:
            next_mask = transition.next_observation_mask
            if next_mask.dim() == 1:
                next_mask = next_mask.unsqueeze(-1)
            self.next_observation_mask[step].copy_(next_mask.to(dtype=torch.bool))
        if transition.adaboot_use_estimator_mask is None:
            self.adaboot_use_estimator_mask[step].fill_(True)
        else:
            mask = transition.adaboot_use_estimator_mask
            if mask.dim() == 1:
                mask = mask.unsqueeze(-1)
            self.adaboot_use_estimator_mask[step].copy_(mask.to(dtype=torch.bool))

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 8):
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        observations = self.observations.flatten(0, 1)
        next_observations = self.next_observations.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)
        next_observation_mask = self.next_observation_mask.flatten(0, 1)
        adaboot_use_estimator_mask = self.adaboot_use_estimator_mask.flatten(0, 1)

        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size
                batch_idx = indices[start:stop]
                obs_batch = observations[batch_idx]
                if self.cenet_actor_codes is not None:
                    obs_batch = obs_batch.clone(recurse=False)
                    obs_batch["_cenet_actor_code"] = self.cenet_actor_codes.flatten(0, 1)[batch_idx]

                yield (
                    obs_batch,
                    next_observations[batch_idx],
                    actions[batch_idx],
                    values[batch_idx],
                    advantages[batch_idx],
                    returns[batch_idx],
                    old_actions_log_prob[batch_idx],
                    old_mu[batch_idx],
                    old_sigma[batch_idx],
                    next_observation_mask[batch_idx],
                    adaboot_use_estimator_mask[batch_idx],
                    (None, None),
                    None,
                )
