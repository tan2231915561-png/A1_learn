"""DreamWaQ 网络。

数据主路径：270D 六帧历史本体观测 -> CENet(过去五帧 225D，速度 3D + 环境上下文 16D)
-> Actor(当前观测 45D + 3D + 16D) -> 12 个关节动作。
Critic 额外读取地形高度和真实机体速度，维度由 critic 观测组决定，仅在训练时使用。
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, NoReturn

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

try:
    from tensordict import TensorDict
except ModuleNotFoundError:  # pragma: no cover - imported in the IsaacLab environment.
    TensorDict = Any

try:
    from rsl_rl.networks import EmpiricalNormalization
except ModuleNotFoundError:  # pragma: no cover - unit tests can still use the core modules.
    try:
        from rsl_rl.modules import EmpiricalNormalization
    except ModuleNotFoundError:  # pragma: no cover - unit tests can still use the core modules.
        EmpiricalNormalization = None


def _activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "elu":
        return nn.ELU()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "gelu":
        return nn.GELU()
    if key in {"silu", "swish"}:
        return nn.SiLU()
    raise ValueError(f"unsupported activation: {name}")


def _mlp(input_dim: int, hidden_dims: list[int] | tuple[int, ...], output_dim: int, activation: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    last_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(last_dim, hidden_dim))
        layers.append(_activation(activation))
        last_dim = hidden_dim
    layers.append(nn.Linear(last_dim, output_dim))
    return nn.Sequential(*layers)


def coefficient_of_variation(values: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    """Return reward coefficient of variation used by DreamWaQ AdaBoot."""
    flat = values.float().reshape(-1)
    if flat.numel() == 0:
        return flat.new_tensor(1.0)
    mean = flat.mean().abs().clamp_min(eps)
    if flat.numel() == 1:
        return flat.new_tensor(1.0)
    return flat.std(unbiased=False) / mean


def adaboot_probability(values: torch.Tensor) -> torch.Tensor:
    """DreamWaQ adaptive bootstrapping probability: p_boot = 1 - tanh(CV(R))."""
    return 1.0 - torch.tanh(coefficient_of_variation(values))


class CENetOutput(NamedTuple):
    """CENet 的完整训练输出；部署时只使用 velocity 和 context。"""

    velocity: torch.Tensor
    context: torch.Tensor
    reconstructed_next_obs: torch.Tensor
    latent_mu: torch.Tensor
    latent_logvar: torch.Tensor
    velocity_mu: torch.Tensor
    velocity_logvar: torch.Tensor


class ContextAidedEstimator(nn.Module):
    """Context-aided estimator network from DreamWaQ.

    It consumes temporal proprioceptive observations and jointly estimates
    body velocity plus a latent context, while reconstructing the next
    proprioceptive observation through a beta-VAE objective.
    """

    def __init__(
        self,
        obs_dim: int,
        history_length: int = 5,
        velocity_dim: int = 3,
        context_dim: int = 16,
        sample_velocity: bool = False,
        encoder_hidden_dims: list[int] | tuple[int, ...] = (128, 64),
        decoder_hidden_dims: list[int] | tuple[int, ...] = (64, 128),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.history_length = int(history_length)
        self.velocity_dim = int(velocity_dim)
        self.context_dim = int(context_dim)
        self.sample_velocity = bool(sample_velocity)

        history_dim = self.obs_dim * self.history_length
        velocity_output_dim = 2 * self.velocity_dim if self.sample_velocity else self.velocity_dim
        self.encoder = _mlp(history_dim, encoder_hidden_dims, velocity_output_dim + 2 * self.context_dim, activation)
        self.decoder = _mlp(self.context_dim + self.velocity_dim, decoder_hidden_dims, self.obs_dim, activation)

    @torch.jit.unused
    def forward(
        self,
        obs_history: torch.Tensor,
        current_obs: torch.Tensor | None = None,
        force_sample: bool = False,
    ) -> CENetOutput:
        # 训练路径保留均值/方差和重建结果，用于速度监督、VAE KL 和下一观测重建。
        flat_history = self.flatten_history(obs_history)
        if current_obs is None:
            current_obs = flat_history[:, -self.obs_dim :]

        encoded = self.encoder(flat_history)
        velocity_mu, velocity_logvar, latent_stats = self._split_encoded(encoded)
        velocity = self.reparameterize(
            velocity_mu,
            velocity_logvar,
            force_sample=force_sample and self.sample_velocity,
        )
        latent_mu, latent_logvar = latent_stats.chunk(2, dim=-1)
        latent_logvar = latent_logvar.clamp(min=-5.0, max=5.0)
        context = self.reparameterize(latent_mu, latent_logvar, force_sample=force_sample)
        decoder_input = torch.cat((context, velocity), dim=-1)
        reconstructed_next_obs = self.decoder(decoder_input)
        return CENetOutput(
            velocity,
            context,
            reconstructed_next_obs,
            latent_mu,
            latent_logvar,
            velocity_mu,
            velocity_logvar,
        )

    @torch.jit.unused
    def deterministic(self, obs_history: torch.Tensor, current_obs: torch.Tensor | None = None) -> CENetOutput:
        flat_history = self.flatten_history(obs_history)
        if current_obs is None:
            current_obs = flat_history[:, -self.obs_dim :]
        encoded = self.encoder(flat_history)
        velocity, velocity_logvar, latent_stats = self._split_encoded(encoded)
        latent_mu, latent_logvar = latent_stats.chunk(2, dim=-1)
        latent_logvar = latent_logvar.clamp(min=-5.0, max=5.0)
        decoder_input = torch.cat((latent_mu, velocity), dim=-1)
        reconstructed_next_obs = self.decoder(decoder_input)
        return CENetOutput(
            velocity,
            latent_mu,
            reconstructed_next_obs,
            latent_mu,
            latent_logvar,
            velocity,
            velocity_logvar,
        )

    def infer(self, obs_history: torch.Tensor, current_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """部署路径：使用确定性均值，避免采样噪声造成步态抖动。"""

        encoded = self.encoder(obs_history)
        velocity, _, latent_stats = self._split_encoded(encoded)
        latent_mu, _ = latent_stats.chunk(2, dim=-1)
        return velocity, latent_mu

    @torch.jit.unused
    def loss(
        self,
        output: CENetOutput,
        target_velocity: torch.Tensor,
        target_next_obs: torch.Tensor,
        beta: float = 1.0,
        reconstruction_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        estimation = F.mse_loss(output.velocity, target_velocity)
        reconstruction_error = (output.reconstructed_next_obs - target_next_obs).pow(2)
        if reconstruction_mask is None:
            reconstruction = reconstruction_error.mean()
        else:
            mask = reconstruction_mask.to(device=reconstruction_error.device, dtype=torch.bool)
            if mask.dim() == 1:
                mask = mask.unsqueeze(-1)
            if mask.any():
                reconstruction = reconstruction_error.masked_select(mask.expand_as(reconstruction_error)).mean()
            else:
                reconstruction = reconstruction_error.sum() * 0.0
        kl_per_sample = -0.5 * torch.sum(
            1.0 + output.latent_logvar - output.latent_mu.pow(2) - output.latent_logvar.exp(),
            dim=-1,
        )
        kl = torch.mean(kl_per_sample)
        total = estimation + reconstruction + float(beta) * kl
        return {
            "total": total,
            "estimation": estimation,
            "reconstruction": reconstruction,
            "kl": kl,
        }

    @torch.jit.unused
    def flatten_history(self, obs_history: torch.Tensor) -> torch.Tensor:
        if obs_history.dim() == 3:
            if obs_history.shape[1] != self.history_length or obs_history.shape[2] != self.obs_dim:
                raise ValueError(
                    "obs_history must have shape "
                    f"(N, {self.history_length}, {self.obs_dim}), got {tuple(obs_history.shape)}"
                )
            return obs_history.reshape(obs_history.shape[0], self.history_length * self.obs_dim)
        if obs_history.dim() == 2:
            expected_dim = self.history_length * self.obs_dim
            if obs_history.shape[-1] != expected_dim:
                raise ValueError(f"flat obs_history dim must be {expected_dim}, got {obs_history.shape[-1]}")
            return obs_history
        raise ValueError(f"obs_history must be rank 2 or 3, got rank {obs_history.dim()}")

    def _split_encoded(self, encoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.sample_velocity:
            velocity_mu = encoded[:, : self.velocity_dim]
            velocity_logvar = encoded[:, self.velocity_dim : 2 * self.velocity_dim].clamp(min=-5.0, max=5.0)
            latent_stats = encoded[:, 2 * self.velocity_dim :]
            return velocity_mu, velocity_logvar, latent_stats
        velocity = encoded[:, : self.velocity_dim]
        velocity_logvar = torch.zeros_like(velocity)
        latent_stats = encoded[:, self.velocity_dim :]
        return velocity, velocity_logvar, latent_stats

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, force_sample: bool = False) -> torch.Tensor:
        if not force_sample and not mu.requires_grad:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std


class DreamWaQPolicyCore(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        velocity_dim: int,
        context_dim: int,
        action_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.net = _mlp(obs_dim + velocity_dim + context_dim, hidden_dims, action_dim, activation)

    def forward(self, current_obs: torch.Tensor, velocity: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((current_obs, velocity, context), dim=-1))


class DreamWaQHistoryMLP(nn.Module):
    """Plain temporal encoder used by the history-MLP actor ablation.

    The encoder consumes the five past proprioceptive frames directly and
    emits the same velocity/context feature contract as CENet.  Keeping that
    contract lets the existing policy core and old actor checkpoints remain
    reusable while removing CENet from the action path.
    """

    def __init__(
        self,
        obs_dim: int,
        history_length: int,
        output_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (128, 64),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.net = _mlp(obs_dim * history_length, hidden_dims, output_dim, activation)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return self.net(history)


def reorder_term_major_history(
    history: torch.Tensor,
    history_length: int,
    current_obs_dim: int,
    term_dims: tuple[int, ...] | list[int] | None,
) -> torch.Tensor:
    """Convert IsaacLab term-major flattened history into frame-major history."""
    if term_dims is None or history.dim() != 2:
        return history
    if sum(term_dims) != current_obs_dim:
        raise ValueError(f"actor observation term dims must sum to {current_obs_dim}, got {term_dims}")
    expected_dim = history_length * current_obs_dim
    if history.shape[-1] != expected_dim:
        raise ValueError(f"history dim must be {expected_dim}, got {history.shape[-1]}")
    chunks = []
    start = 0
    for term_dim in term_dims:
        width = term_dim * history_length
        term_history = history[:, start : start + width].reshape(history.shape[0], history_length, term_dim)
        chunks.append(term_history)
        start += width
    if start != history.shape[-1]:
        raise ValueError(f"term dims consumed {start} history values, got {history.shape[-1]}")
    return torch.cat(chunks, dim=-1).reshape(history.shape[0], history_length * current_obs_dim)


class DreamWaQInferenceActor(nn.Module):
    """Single-input deployable CENet actor: history -> CENet -> action."""

    def __init__(
        self,
        cenet: ContextAidedEstimator,
        actor_core: DreamWaQPolicyCore,
        obs_dim: int,
        actor_obs_term_dims: tuple[int, ...] | list[int] | None = None,
        history_includes_current: bool = False,
    ) -> None:
        super().__init__()
        self.cenet = cenet
        self.actor_core = actor_core
        self.obs_dim = int(obs_dim)
        self.actor_obs_term_dims = tuple(actor_obs_term_dims) if actor_obs_term_dims is not None else None
        self.history_includes_current = bool(history_includes_current)
        self.source_history_length = self.cenet.history_length + int(self.history_includes_current)
        self.history_normalizer: nn.Module = nn.Identity()
        self.in_features = self.cenet.obs_dim * self.source_history_length
        if self.actor_obs_term_dims is None:
            self.register_buffer("_term_dims_tensor", torch.empty(0, dtype=torch.long), persistent=False)
        else:
            self.register_buffer(
                "_term_dims_tensor",
                torch.tensor(self.actor_obs_term_dims, dtype=torch.long),
                persistent=False,
            )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        history = self._reorder_history_for_export(history)
        history_shape = history.shape
        history = self.history_normalizer(history.reshape(-1, self.obs_dim)).reshape(history_shape)
        current_obs = history[:, -self.obs_dim :]
        cenet_history = history[:, : -self.obs_dim] if self.history_includes_current else history
        velocity, context = self.cenet.infer(cenet_history, current_obs)
        actions = self.actor_core(current_obs, velocity, context)
        if not bool(torch.isfinite(actions).all()):
            raise RuntimeError("DreamWaQ inference action contains non-finite values")
        return torch.clamp(actions, min=-20.0, max=20.0)

    def _reorder_history_for_export(self, history: torch.Tensor) -> torch.Tensor:
        if self._term_dims_tensor.numel() == 0 or history.dim() != 2:
            return history
        chunks = torch.jit.annotate(list[torch.Tensor], [])
        start = 0
        for term_index in range(int(self._term_dims_tensor.numel())):
            term_dim = int(self._term_dims_tensor[term_index].item())
            width = term_dim * self.source_history_length
            term_history = history[:, start : start + width].reshape(
                history.shape[0], self.source_history_length, term_dim
            )
            chunks.append(term_history)
            start += width
        return torch.cat(chunks, dim=-1).reshape(history.shape[0], self.source_history_length * self.obs_dim)

    @torch.jit.unused
    def __getitem__(self, index: int) -> "DreamWaQInferenceActor":
        """Expose input width for IsaacLab's ONNX exporter, which expects Sequential-like actors."""
        if index != 0:
            raise IndexError(index)
        return self


class DreamWaQHistoryMLPInferenceActor(DreamWaQInferenceActor):
    """Single-input deployable actor: history -> MLP -> action."""

    def __init__(
        self,
        cenet: ContextAidedEstimator,
        actor_core: DreamWaQPolicyCore,
        history_mlp: DreamWaQHistoryMLP,
        obs_dim: int,
        actor_obs_term_dims: tuple[int, ...] | list[int] | None = None,
        history_includes_current: bool = False,
    ) -> None:
        super().__init__(
            cenet,
            actor_core,
            obs_dim,
            actor_obs_term_dims=actor_obs_term_dims,
            history_includes_current=history_includes_current,
        )
        self.history_mlp = history_mlp

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        history = self._reorder_history_for_export(history)
        history_shape = history.shape
        history = self.history_normalizer(history.reshape(-1, self.obs_dim)).reshape(history_shape)
        current_obs = history[:, -self.obs_dim :]
        mlp_history = history[:, : -self.obs_dim] if self.history_includes_current else history
        features = self.history_mlp(mlp_history)
        velocity = features[:, : self.cenet.velocity_dim]
        context = features[:, self.cenet.velocity_dim :]
        actions = self.actor_core(current_obs, velocity, context)
        if not bool(torch.isfinite(actions).all()):
            raise RuntimeError("DreamWaQ history-MLP inference action contains non-finite values")
        return torch.clamp(actions, min=-20.0, max=20.0)


class DreamWaQValueCore(nn.Module):
    def __init__(
        self,
        critic_obs_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.net = _mlp(critic_obs_dim, hidden_dims, 1, activation)

    def forward(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.net(critic_obs)


class DreamWaQActorCritic(nn.Module):
    """RSL-RL compatible DreamWaQ actor-critic.

    The actor receives only temporal proprioception plus CENet estimates.
    The critic can receive privileged observations according to the env
    observation mapping.
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        velocity_target_normalization: bool = False,
        actor_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        critic_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        cenet_encoder_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        cenet_decoder_hidden_dims: tuple[int, ...] | list[int] = (64, 128),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        min_action_std: float = 0.10,
        max_action_std: float = 2.0,
        noise_std_type: str = "scalar",
        state_dependent_std: bool = False,
        history_length: int = 5,
        history_includes_current: bool = False,
        current_obs_dim: int | None = None,
        velocity_dim: int = 3,
        context_dim: int = 16,
        history_obs_group: str = "policy",
        current_obs_group: str | None = None,
        velocity_target_group: str | None = None,
        critic_velocity_slice: tuple[int, int] | None = None,
        actor_obs_term_dims: tuple[int, ...] | list[int] | None = None,
        actor_cenet_mode: str = "deterministic",
        cenet_sample_velocity: bool = False,
        detach_cenet_for_actor: bool = False,
        actor_input_mode: str = "cenet",
        history_mlp_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        **kwargs: dict[str, Any],
    ) -> None:
        if kwargs:
            print(
                "DreamWaQActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs])
            )
        super().__init__()
        if state_dependent_std:
            raise ValueError("DreamWaQActorCritic does not implement state-dependent std yet.")

        self.obs_groups = obs_groups
        self.history_length = int(history_length)
        self.history_includes_current = bool(history_includes_current)
        self.source_history_length = self.history_length + int(self.history_includes_current)
        self.velocity_dim = int(velocity_dim)
        self.context_dim = int(context_dim)
        self.history_obs_group = history_obs_group
        self.current_obs_group = current_obs_group
        self.velocity_target_group = velocity_target_group
        self.critic_velocity_slice = critic_velocity_slice
        self.actor_obs_term_dims = tuple(actor_obs_term_dims) if actor_obs_term_dims is not None else None
        self.actor_cenet_mode = str(actor_cenet_mode)
        if self.actor_cenet_mode not in {"deterministic", "sample"}:
            raise ValueError(
                f"actor_cenet_mode must be 'deterministic' or 'sample', got {self.actor_cenet_mode!r}"
            )
        self.cenet_sample_velocity = bool(cenet_sample_velocity)
        self.detach_cenet_for_actor = bool(detach_cenet_for_actor)
        self.actor_input_mode = str(actor_input_mode)
        if self.actor_input_mode not in {"cenet", "history_mlp"}:
            raise ValueError(f"actor_input_mode must be 'cenet' or 'history_mlp', got {self.actor_input_mode!r}")
        self.noise_std_type = noise_std_type
        self.state_dependent_std = False
        self.min_action_std = float(min_action_std)
        self.max_action_std = float(max_action_std)
        if not 0.0 < self.min_action_std <= self.max_action_std:
            raise ValueError(
                "action std bounds must satisfy 0 < min_action_std <= max_action_std, got "
                f"{self.min_action_std} and {self.max_action_std}"
            )

        if history_obs_group not in obs:
            raise ValueError(f"history obs group '{history_obs_group}' not in observations: {list(obs.keys())}")

        history_dim = obs[history_obs_group].shape[-1]
        if current_obs_group is not None and current_obs_group not in obs:
            raise ValueError(f"current obs group '{current_obs_group}' not in observations: {list(obs.keys())}")
        if velocity_target_group is not None and velocity_target_group not in obs:
            raise ValueError(f"velocity target group '{velocity_target_group}' not in observations: {list(obs.keys())}")
        if current_obs_dim is None:
            if current_obs_group is not None:
                current_obs_dim = obs[current_obs_group].shape[-1]
            elif history_dim % self.source_history_length != 0:
                raise ValueError(
                    f"history dim {history_dim} is not divisible by source history length "
                    f"{self.source_history_length}; "
                    "pass current_obs_dim explicitly"
                )
            else:
                current_obs_dim = history_dim // self.source_history_length
        self.current_obs_dim = int(current_obs_dim)
        if self.actor_obs_term_dims is not None:
            if sum(self.actor_obs_term_dims) != self.current_obs_dim:
                raise ValueError(
                    "actor_obs_term_dims must sum to current_obs_dim "
                    f"{self.current_obs_dim}, got {self.actor_obs_term_dims}"
                )
            expected_history_dim = self.current_obs_dim * self.source_history_length
            if history_dim != expected_history_dim:
                raise ValueError(f"history dim must be {expected_history_dim}, got {history_dim}")

        num_critic_obs = 0
        for obs_group in obs_groups["critic"]:
            assert len(obs[obs_group].shape) == 2, "DreamWaQActorCritic only supports 1D critic observations."
            num_critic_obs += obs[obs_group].shape[-1]

        self.cenet = ContextAidedEstimator(
            obs_dim=self.current_obs_dim,
            history_length=self.history_length,
            velocity_dim=self.velocity_dim,
            context_dim=self.context_dim,
            sample_velocity=self.cenet_sample_velocity,
            encoder_hidden_dims=cenet_encoder_hidden_dims,
            decoder_hidden_dims=cenet_decoder_hidden_dims,
            activation=activation,
        )
        self._actor_core = DreamWaQPolicyCore(
            obs_dim=self.current_obs_dim,
            velocity_dim=self.velocity_dim,
            context_dim=self.context_dim,
            action_dim=num_actions,
            hidden_dims=actor_hidden_dims,
            activation=activation,
        )
        history_mlp = (
            DreamWaQHistoryMLP(
                obs_dim=self.current_obs_dim,
                history_length=self.history_length,
                output_dim=self.velocity_dim + self.context_dim,
                hidden_dims=history_mlp_hidden_dims,
                activation=activation,
            )
            if self.actor_input_mode == "history_mlp"
            else None
        )
        if self.actor_input_mode == "history_mlp":
            self.actor = DreamWaQHistoryMLPInferenceActor(
                self.cenet,
                self._actor_core,
                history_mlp,
                self.current_obs_dim,
                actor_obs_term_dims=self.actor_obs_term_dims,
                history_includes_current=self.history_includes_current,
            )
        else:
            self.actor = DreamWaQInferenceActor(
                self.cenet,
                self._actor_core,
                self.current_obs_dim,
                actor_obs_term_dims=self.actor_obs_term_dims,
                history_includes_current=self.history_includes_current,
            )
        self.critic = DreamWaQValueCore(num_critic_obs, hidden_dims=critic_hidden_dims, activation=activation)

        self.actor_obs_normalization = actor_obs_normalization
        self.critic_obs_normalization = critic_obs_normalization
        self.velocity_target_normalization = velocity_target_normalization
        if actor_obs_normalization:
            if EmpiricalNormalization is None:
                raise ModuleNotFoundError("rsl_rl is required for actor observation normalization")
            self.actor_history_normalizer = EmpiricalNormalization(self.current_obs_dim)
        else:
            self.actor_history_normalizer = nn.Identity()
        # Isaac Lab's generic exporter applies this before the 225D actor input.
        # DreamWaQ normalization must happen after history reordering, inside actor.
        self.actor_obs_normalizer = nn.Identity()
        self.actor.history_normalizer = self.actor_history_normalizer
        if critic_obs_normalization:
            if EmpiricalNormalization is None:
                raise ModuleNotFoundError("rsl_rl is required for critic observation normalization")
            self.critic_obs_normalizer = EmpiricalNormalization(num_critic_obs)
        else:
            self.critic_obs_normalizer = nn.Identity()
        if velocity_target_normalization:
            if EmpiricalNormalization is None:
                raise ModuleNotFoundError("rsl_rl is required for velocity target normalization")
            self.velocity_target_normalizer = EmpiricalNormalization(self.velocity_dim)
        else:
            self.velocity_target_normalizer = nn.Identity()

        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"unknown standard deviation type: {self.noise_std_type}")

        self.distribution: Normal | None = None
        Normal.set_default_validate_args(False)
        self._last_cenet_output: CENetOutput | None = None
        self._last_actor_input: dict[str, torch.Tensor] | None = None
        self.project_action_std_()

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass

    @property
    def history_mlp(self) -> DreamWaQHistoryMLP | None:
        if self.actor_input_mode != "history_mlp":
            return None
        return self.actor.history_mlp

    def forward(self) -> NoReturn:
        raise NotImplementedError

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    def act(self, obs: TensorDict, **kwargs: dict[str, Any]) -> torch.Tensor:
        """训练时从高斯策略采样动作。"""

        mean = self.compute_action_mean(obs, deterministic_cenet=False, **kwargs)
        self._update_distribution(mean)
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        """推理时直接返回确定性动作均值。"""

        return self.compute_action_mean(obs, deterministic_cenet=True)

    def evaluate(self, obs: TensorDict, **kwargs: dict[str, Any]) -> torch.Tensor:
        del kwargs
        critic_obs = self.critic_obs_normalizer(self.get_critic_obs(obs))
        return self.critic(critic_obs)

    def compute_action_mean(
        self,
        obs: TensorDict,
        deterministic_cenet: bool = False,
        privileged_velocity: torch.Tensor | None = None,
        use_estimator_mask: torch.Tensor | None = None,
        **kwargs: dict[str, Any],
    ) -> torch.Tensor:
        del kwargs
        # Isaac Lab 按 observation term 存历史；CENet 需要按时间帧排列。
        history, current_obs = self.split_actor_history(obs)
        if self.actor_input_mode == "history_mlp":
            features = self.history_mlp(history)
            velocity = features[:, : self.velocity_dim]
            context = features[:, self.velocity_dim :]
            cenet_output = None
        elif deterministic_cenet or self.actor_cenet_mode == "deterministic":
            cenet_output = self.cenet.deterministic(history, current_obs)
            velocity = cenet_output.velocity
            context = cenet_output.context
        else:
            cenet_output = self.cenet(history, current_obs, force_sample=True)
            velocity = cenet_output.velocity
            context = cenet_output.context
        if privileged_velocity is not None:
            # AdaBoot 逐环境选择估计速度或 critic 真值速度，使早期训练不过度依赖尚未收敛的 CENet。
            if use_estimator_mask is None:
                use_estimator_mask = torch.ones(velocity.shape[0], 1, dtype=torch.bool, device=velocity.device)
            elif use_estimator_mask.dim() == 1:
                use_estimator_mask = use_estimator_mask.unsqueeze(-1)
            velocity = torch.where(use_estimator_mask.to(torch.bool), velocity, privileged_velocity)
        actor_velocity = velocity.detach() if self.detach_cenet_for_actor else velocity
        actor_context = context.detach() if self.detach_cenet_for_actor else context
        self._last_cenet_output = cenet_output
        self._last_actor_input = {"current_obs": current_obs, "velocity": actor_velocity, "context": actor_context}
        mean = self._actor_core(current_obs, actor_velocity, actor_context)
        return self._bounded_action_mean(mean)

    def cenet_loss(
        self,
        obs: TensorDict,
        target_velocity: torch.Tensor,
        beta: float = 1.0,
        next_obs: TensorDict | None = None,
        reconstruction_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """计算速度估计、下一观测重建和 VAE KL 三项辅助损失。"""

        history, current_obs = self.split_actor_history(obs)
        output = self.cenet(history, current_obs)
        if next_obs is None:
            target_next = current_obs
        else:
            _, target_next = self.split_actor_history(next_obs)
        return self.cenet.loss(output, target_velocity, target_next, beta=beta, reconstruction_mask=reconstruction_mask)

    def get_actor_history(self, obs: TensorDict) -> torch.Tensor:
        return obs[self.history_obs_group]

    def split_actor_history(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        """Return past-only CENet history and the current actor observation."""

        ordered = self.reorder_history(self.get_actor_history(obs))
        ordered = self.normalize_actor_history(ordered)
        current_obs = self.get_current_actor_obs(obs, ordered)
        if self.history_includes_current:
            return ordered[:, : -self.current_obs_dim], current_obs
        return ordered, current_obs

    def get_current_actor_obs(self, obs: TensorDict, history: torch.Tensor | None = None) -> torch.Tensor:
        if self.current_obs_group is not None:
            return obs[self.current_obs_group]
        if history is None:
            history = self.get_actor_history(obs)
        return history[:, -self.current_obs_dim :]

    def reorder_history(self, history: torch.Tensor) -> torch.Tensor:
        """Convert IsaacLab term-major flattened history into frame-major history."""
        return reorder_term_major_history(
            history,
            self.source_history_length,
            self.current_obs_dim,
            self.actor_obs_term_dims,
        )

    def normalize_actor_history(self, history: torch.Tensor) -> torch.Tensor:
        """Apply one shared per-feature normalizer to every frame in the history window."""
        original_shape = history.shape
        frames = history.reshape(-1, self.current_obs_dim)
        return self.actor_history_normalizer(frames).reshape(original_shape)

    def get_next_obs_target_from_history(self, history: torch.Tensor) -> torch.Tensor:
        return history[:, -self.current_obs_dim :]

    def get_critic_obs(self, obs: TensorDict) -> torch.Tensor:
        obs_list = [obs[obs_group] for obs_group in self.obs_groups["critic"]]
        return torch.cat(obs_list, dim=-1)

    def get_critic_velocity_target(self, obs: TensorDict) -> torch.Tensor:
        target = self.get_raw_critic_velocity_target(obs)
        return self.velocity_target_normalizer(target)

    def get_raw_cenet_velocity(self, velocity: torch.Tensor) -> torch.Tensor:
        inverse = getattr(self.velocity_target_normalizer, "inverse", None)
        return inverse(velocity) if callable(inverse) else velocity

    def get_raw_critic_velocity_target(self, obs: TensorDict) -> torch.Tensor:
        if self.velocity_target_group is not None:
            target = obs[self.velocity_target_group]
            if target.shape[-1] != self.velocity_dim:
                raise ValueError(
                    f"velocity target group '{self.velocity_target_group}' produced dim "
                    f"{target.shape[-1]}, expected {self.velocity_dim}"
                )
            return target
        critic_obs = self.get_critic_obs(obs)
        if self.critic_velocity_slice is None:
            start = self.current_obs_dim
            stop = start + self.velocity_dim
        else:
            start, stop = self.critic_velocity_slice
        target = critic_obs[:, start:stop]
        if target.shape[-1] != self.velocity_dim:
            raise ValueError(
                f"critic velocity slice [{start}:{stop}] produced dim {target.shape[-1]}, expected {self.velocity_dim}"
            )
        return target

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        if self.actor_obs_normalization:
            history = self.reorder_history(self.get_actor_history(obs)).reshape(-1, self.current_obs_dim)
            self.actor_history_normalizer.update(history)
        if self.critic_obs_normalization:
            self.critic_obs_normalizer.update(self.get_critic_obs(obs))
        if self.velocity_target_normalization:
            self.velocity_target_normalizer.update(self.get_raw_critic_velocity_target(obs))

    def _update_distribution(self, mean: torch.Tensor) -> None:
        # 这里的限幅是数值保险，不是动作关节限位；动作缩放与关节限位由环境 action term 处理。
        mean = self._bounded_action_mean(mean)
        self.project_action_std_()
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"unknown standard deviation type: {self.noise_std_type}")
        self.distribution = Normal(mean, std)

    @staticmethod
    def _bounded_action_mean(mean: torch.Tensor) -> torch.Tensor:
        if not bool(torch.isfinite(mean).all()):
            raise FloatingPointError("DreamWaQ action mean contains non-finite values")
        return torch.clamp(mean, min=-20.0, max=20.0)

    @torch.no_grad()
    def project_action_std_(self) -> None:
        if self.noise_std_type == "scalar":
            if not bool(torch.isfinite(self.std).all()):
                raise FloatingPointError("DreamWaQ action std contains non-finite values")
            self.std.clamp_(min=self.min_action_std, max=self.max_action_std)
        elif self.noise_std_type == "log":
            if not bool(torch.isfinite(self.log_std).all()):
                raise FloatingPointError("DreamWaQ action log_std contains non-finite values")
            self.log_std.clamp_(
                min=math.log(self.min_action_std),
                max=math.log(self.max_action_std),
            )
        else:
            raise ValueError(f"unknown standard deviation type: {self.noise_std_type}")

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> bool:
        if self.actor_input_mode != "history_mlp" or not strict:
            return super().load_state_dict(state_dict, strict=strict)

        # A history-MLP experiment intentionally starts its new temporal
        # encoder from random weights while reusing the legacy CENet/actor/
        # critic weights.  Reject every incompatibility except those new keys.
        result = super().load_state_dict(state_dict, strict=False)
        invalid_missing = [key for key in result.missing_keys if not key.startswith("actor.history_mlp.")]
        if invalid_missing or result.unexpected_keys:
            raise RuntimeError(
                "incompatible checkpoint for history-MLP actor: "
                f"missing={invalid_missing}, unexpected={result.unexpected_keys}"
            )
        print(
            "[INFO] Loaded legacy DreamWaQ checkpoint; history_mlp parameters remain initialized from config.",
            flush=True,
        )
        return result
