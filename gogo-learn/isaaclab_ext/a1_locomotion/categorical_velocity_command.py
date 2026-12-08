"""Velocity command generator with guaranteed locomotion command families."""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand

from .velocity_command_sampling import sample_velocity_categories, _sample_nonzero_uniform


class CategoricalVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command with explicit command-family coverage."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if getattr(cfg, 'heading_command', False):
            self.metrics['heading_active_fraction'] = torch.zeros(self.num_envs, device=self.device)
        self._simple_x_range = getattr(cfg, "simple_terrain_lin_vel_x", None)
        self._simple_columns = None
        if self._simple_x_range is None:
            return
        low, high = self._simple_x_range
        min_abs = float(getattr(cfg, "min_abs_x", 0.0))
        if (not all(math.isfinite(v) for v in (low, high)) or not low <= 0 <= high
                or ((low, high) != (0.0, 0.0) and max(-low, high) <= min_abs)):
            raise ValueError("simple_terrain_lin_vel_x must be finite, include zero and exceed the dead zone")
        terrain = env.scene.terrain
        if terrain.cfg.terrain_type == "plane":
            return
        generator = terrain.cfg.terrain_generator
        if generator is None or not generator.curriculum:
            raise ValueError("Simple-terrain speed selection requires plane or curriculum terrain")
        names = list(generator.sub_terrains)
        proportions = torch.tensor([t.proportion for t in generator.sub_terrains.values()],
                                   device=self.device)
        cumulative = torch.cumsum(proportions / proportions.sum(), dim=0)
        columns = torch.arange(generator.num_cols, device=self.device) / generator.num_cols + .001
        labels = torch.searchsorted(cumulative, columns, right=True).clamp(max=len(names) - 1)
        simple = torch.tensor([name in ("flat", "random_rough") for name in names], device=self.device)
        self._simple_columns = simple[labels]

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        command, category = sample_velocity_categories(
            len(env_ids),
            device=self.device,
            lin_vel_x=self.cfg.ranges.lin_vel_x,
            lin_vel_y=self.cfg.ranges.lin_vel_y,
            ang_vel_z=self.cfg.ranges.ang_vel_z,
            min_abs_x=float(getattr(self.cfg, "min_abs_x", 0.0)),
            min_abs_y=float(getattr(self.cfg, "min_abs_y", 0.0)),
            min_abs_yaw=float(getattr(self.cfg, "min_abs_yaw", 0.0)),
            probabilities=tuple(getattr(self.cfg, "category_probabilities", (0.10, 0.20, 0.15, 0.20, 0.15, 0.20))),
        )
        self.vel_command_b[env_ids] = command
        self.is_standing_env[env_ids] = category == 0
        self.is_heading_env[env_ids] = False
        if getattr(self.cfg, 'heading_command', False):
            self.heading_target[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(
                *self.cfg.ranges.heading)
            # Heading feedback must not overwrite direct translation or yaw families.
            self.is_heading_env[env_ids] = (
                (category == 5)
                & (torch.rand(len(env_ids), device=self.device) < self.cfg.rel_heading_envs))
        if self._simple_x_range is not None:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            if self._simple_columns is not None:
                types = self._env.scene.terrain.terrain_types[ids].long()
                ids = ids[self._simple_columns[types]]
            # Preserve standing, pure lateral and pure yaw categories exactly.
            ids = ids[self.vel_command_b[ids, 0] != 0]
            if ids.numel():
                self.vel_command_b[ids, 0] = _sample_nonzero_uniform(
                    ids.numel(), self._simple_x_range,
                    float(getattr(self.cfg, "min_abs_x", 0.0)), device=self.device,
                )

    def _update_metrics(self):
        super()._update_metrics()
        if getattr(self.cfg, 'heading_command', False):
            self.metrics['heading_active_fraction'].copy_(self.is_heading_env & ~self.is_standing_env)
