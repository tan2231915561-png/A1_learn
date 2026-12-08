"""RSL-RL runner extension for resumable DreamWaQ training."""

from __future__ import annotations

import math
import os

import torch

from rsl_rl.runners import OnPolicyRunner

from .training_diagnostics import aggregate_episode_metrics, fast_diagnostics_enabled


class DreamWaQOnPolicyRunner(OnPolicyRunner):
    """Save and restore the second Adam state used by CENet."""

    _TERRAIN_STATE_KEY = "terrain_curriculum_state"
    _LEGACY_TERRAIN_MEAN_ENV = "GOGO_TERRAIN_CURRICULUM_RESUME_MEAN"

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        if not fast_diagnostics_enabled():
            return super().log(locs, width=width, pad=pad)
        metrics = aggregate_episode_metrics(locs.get("ep_infos", []))
        for key, value in metrics.items():
            self.writer.add_scalar(key if "/" in key else "Episode/" + key, value, locs["it"])
        # Keep the upstream loss/performance/reward logging and timing unchanged.
        # Its episode reducer repeatedly sends CPU scalars through CUDA, so skip
        # only that reducer and print the already reduced values separately.
        result = super().log({**locs, "ep_infos": []}, width=width, pad=pad)
        if metrics:
            print("".join(f"{(key + ':'):>{pad}} {value:.4f}\n" for key, value in metrics.items()))
        return result

    def schedule_critic_warmup(self) -> None:
        """Warm up the critic before the next PPO iteration."""
        self._critic_warmup_pending = True

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        randomize_episode_lengths = init_at_random_ep_len and not getattr(
            self, "_resumed_from_checkpoint", False
        )
        if getattr(self, "_critic_warmup_pending", False):
            rollouts = self.cfg.get("critic_warmup_rollouts", 0)
            if rollouts:
                self._warmup_critic(rollouts, self.cfg["critic_warmup_steps_per_env"])
                randomize_episode_lengths = False
            self._critic_warmup_pending = False
        return super().learn(num_learning_iterations, randomize_episode_lengths)

    def _warmup_critic(self, rollouts: int, steps_per_env: int) -> None:
        if rollouts < 1 or steps_per_env < 1:
            raise ValueError("Critic warmup needs positive rollout and step counts")
        alg = self.alg
        ppo_storage = alg.storage
        was_training = alg.policy.training
        self._prepare_logging_writer()
        obs = self.env.get_observations().to(self.device)
        alg.policy.eval()
        try:
            if self.is_distributed:
                alg.broadcast_parameters()
            alg.init_storage("rl", self.env.num_envs, steps_per_env, obs, [self.env.num_actions])
            for index in range(1, rollouts + 1):
                with torch.inference_mode():
                    for _ in range(steps_per_env):
                        actions = alg.act(obs)
                        obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                        obs = obs.to(self.device)
                        alg.process_env_step(obs, rewards.to(self.device), dones.to(self.device), extras)
                    alg.compute_returns(obs)
                loss = alg.update_critic()
                if self.writer is not None:
                    self.writer.add_scalar("CriticWarmup/value_loss", loss, index)
                if self.gpu_global_rank == 0:
                    print(f"[Critic warmup] {index}/{rollouts}, {steps_per_env} steps/env, value loss {loss:.5f}", flush=True)
        finally:
            alg.storage = ppo_storage
            alg.policy.train(was_training)

    def _terrain_curriculum(self):
        env = getattr(self, "env", None)
        base_env = getattr(env, "unwrapped", None)
        scene = getattr(base_env, "scene", None)
        terrain = getattr(scene, "terrain", None)
        if terrain is None or not hasattr(base_env, "_gogo_public_like_terrain_curriculum_started"):
            return None
        required = ("terrain_levels", "terrain_types", "terrain_origins", "env_origins")
        if any(getattr(terrain, name, None) is None for name in required):
            return None
        return base_env, terrain

    def _terrain_curriculum_state_dict(self) -> dict | None:
        curriculum = self._terrain_curriculum()
        if curriculum is None:
            return None
        _, terrain = curriculum
        return {
            "version": 1,
            "terrain_levels": terrain.terrain_levels.detach().cpu().clone(),
            "terrain_types": terrain.terrain_types.detach().cpu().clone(),
            "terrain_grid_shape": tuple(int(value) for value in terrain.terrain_origins.shape[:2]),
            "mean_level": float(terrain.terrain_levels.float().mean().item()),
        }

    @staticmethod
    def _levels_with_mean(levels: torch.Tensor, mean_level: float, max_terrain_level: int) -> torch.Tensor:
        if not math.isfinite(mean_level):
            raise ValueError(f"terrain curriculum mean must be finite, got {mean_level}")
        if levels.numel() == 0 or max_terrain_level <= 0:
            raise ValueError("terrain curriculum requires environments and at least one terrain level")

        target = min(max(float(mean_level), 0.0), float(max_terrain_level - 1))
        lower = math.floor(target)
        upper = min(lower + 1, max_terrain_level - 1)
        restored = torch.full_like(levels, lower)
        upper_count = int(round((target - lower) * levels.numel()))
        if upper_count > 0 and upper > lower:
            indices = torch.div(
                torch.arange(upper_count, device=levels.device) * levels.numel(),
                upper_count,
                rounding_mode="floor",
            )
            restored[indices] = upper
        return restored

    def _restore_terrain_curriculum(self, loaded_dict: dict) -> None:
        curriculum = self._terrain_curriculum()
        if curriculum is None:
            return
        base_env, terrain = curriculum
        state = loaded_dict.get(self._TERRAIN_STATE_KEY)
        restore_mode = None

        current_grid_shape = tuple(int(value) for value in terrain.terrain_origins.shape[:2])
        if state is not None:
            saved_levels = state["terrain_levels"].to(
                device=terrain.terrain_levels.device,
                dtype=terrain.terrain_levels.dtype,
            )
            saved_types = state["terrain_types"].to(
                device=terrain.terrain_types.device,
                dtype=terrain.terrain_types.dtype,
            )
            exact_shape = (
                saved_levels.shape == terrain.terrain_levels.shape
                and saved_types.shape == terrain.terrain_types.shape
                and tuple(state.get("terrain_grid_shape", ())) == current_grid_shape
            )
            if exact_shape:
                terrain.terrain_levels.copy_(saved_levels)
                terrain.terrain_types.copy_(saved_types)
                restore_mode = "exact"
            else:
                terrain.terrain_levels.copy_(
                    self._levels_with_mean(
                        terrain.terrain_levels,
                        float(state["mean_level"]),
                        int(terrain.max_terrain_level),
                    )
                )
                restore_mode = "resampled"
        else:
            legacy_mean = os.environ.get(self._LEGACY_TERRAIN_MEAN_ENV)
            if legacy_mean is None:
                print("[INFO] Checkpoint has no terrain curriculum state; keeping initialized terrain levels.", flush=True)
                return
            terrain.terrain_levels.copy_(
                self._levels_with_mean(
                    terrain.terrain_levels,
                    float(legacy_mean),
                    int(terrain.max_terrain_level),
                )
            )
            restore_mode = "legacy-mean"

        max_level, num_types = current_grid_shape
        if bool(torch.any((terrain.terrain_levels < 0) | (terrain.terrain_levels >= max_level))):
            raise ValueError("checkpoint terrain levels are incompatible with the current terrain grid")
        if bool(torch.any((terrain.terrain_types < 0) | (terrain.terrain_types >= num_types))):
            raise ValueError("checkpoint terrain types are incompatible with the current terrain grid")
        terrain.env_origins.copy_(
            terrain.terrain_origins[terrain.terrain_levels.long(), terrain.terrain_types.long()]
        )

        restored_levels = terrain.terrain_levels.clone()
        base_env._gogo_public_like_terrain_curriculum_started = False
        self.env.reset()
        if not torch.equal(terrain.terrain_levels, restored_levels):
            raise RuntimeError("terrain curriculum changed while resetting the restored environments")
        print(
            f"[INFO] Restored terrain curriculum: mode={restore_mode}, "
            f"mean_level={terrain.terrain_levels.float().mean().item():.4f}, "
            f"num_envs={terrain.terrain_levels.numel()}",
            flush=True,
        )

    def save(self, path: str, infos=None):
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        if hasattr(self.alg.policy, "history_includes_current"):
            saved_dict["dreamwaq_observation_contract"] = {
                "history_length": self.alg.policy.history_length,
                "history_includes_current": self.alg.policy.history_includes_current,
                "current_obs_dim": self.alg.policy.current_obs_dim,
                "reconstruction_target_group": self.alg.policy.reconstruction_target_group,
                "cenet_sample_velocity": self.alg.policy.cenet_sample_velocity,
                "actor_cenet_mode": self.alg.policy.actor_cenet_mode,
                "actor_conditioning_group": getattr(self.alg.policy, "actor_conditioning_group", None),
            }
        contract = getattr(getattr(getattr(getattr(self, "env", None), "unwrapped", None), "cfg", None),
                           "privileged_critic_contract", None)
        if contract is not None:
            saved_dict["privileged_critic_contract"] = contract
        cenet_optimizer = getattr(self.alg, "cenet_optimizer", None)
        if cenet_optimizer is not None:
            saved_dict["cenet_optimizer_state_dict"] = cenet_optimizer.state_dict()
        terrain_state = self._terrain_curriculum_state_dict()
        if terrain_state is not None:
            saved_dict[self._TERRAIN_STATE_KEY] = terrain_state
        if getattr(self.alg, "rnd", None):
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        torch.save(saved_dict, path)

        if getattr(self, "logger_type", None) in ["neptune", "wandb"] and not getattr(self, "disable_logs", False):
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        infos = loaded_dict.get("infos")
        if load_optimizer and loaded_dict.get("requires_optimizer_reset", False):
            raise ValueError("migrated checkpoint requires load_optimizer=False")
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        if getattr(self.alg, "rnd", None):
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        if load_optimizer and resumed_training:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            cenet_optimizer = getattr(self.alg, "cenet_optimizer", None)
            cenet_state = loaded_dict.get("cenet_optimizer_state_dict")
            if cenet_optimizer is not None and cenet_state is not None:
                cenet_optimizer.load_state_dict(cenet_state)
            if getattr(self.alg, "rnd", None):
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
            self._resumed_from_checkpoint = True
            self._critic_warmup_pending = isinstance(infos, dict) and infos.get("stage") == "supervised"
            if load_optimizer:
                self._restore_terrain_curriculum(loaded_dict)
        return infos
