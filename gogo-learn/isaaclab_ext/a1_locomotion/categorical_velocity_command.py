"""Velocity command generator with guaranteed locomotion command families."""

from __future__ import annotations

from collections.abc import Sequence

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand

from .velocity_command_sampling import sample_velocity_categories


class CategoricalVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command with explicit command-family coverage."""

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        command, category = sample_velocity_categories(
            len(env_ids),
            device=self.device,
            lin_vel_x=self.cfg.ranges.lin_vel_x,
            lin_vel_y=self.cfg.ranges.lin_vel_y,
            ang_vel_z=self.cfg.ranges.ang_vel_z,
        )
        self.vel_command_b[env_ids] = command
        self.is_standing_env[env_ids] = category == 0
        self.is_heading_env[env_ids] = False
