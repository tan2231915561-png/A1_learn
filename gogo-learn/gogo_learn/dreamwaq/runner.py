"""RSL-RL runner extension for resumable DreamWaQ training."""

from __future__ import annotations

import math
import os

import torch

from rsl_rl.runners import OnPolicyRunner


class DreamWaQOnPolicyRunner(OnPolicyRunner):
    """Save and restore the second Adam state used by CENet."""

    _TERRAIN_STATE_KEY = "terrain_curriculum_state"
    _LEGACY_TERRAIN_MEAN_ENV = "GOGO_TERRAIN_CURRICULUM_RESUME_MEAN"

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        randomize_episode_lengths = init_at_random_ep_len and not getattr(
            self, "_resumed_from_checkpoint", False
        )
        return super().learn(num_learning_iterations, randomize_episode_lengths)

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
            }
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
            if load_optimizer:
                self._restore_terrain_curriculum(loaded_dict)
        return loaded_dict.get("infos")
