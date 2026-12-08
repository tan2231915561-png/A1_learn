"""Expand A1 velocity commands using completed-episode tracking rewards."""

from __future__ import annotations

import math

import torch
from isaaclab.managers import ManagerTermBase


class VelocityTrackingCommandCurriculum(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.command = env.command_manager.get_term(cfg.params.get("command_name", "base_velocity"))
        self._reward_sum = torch.zeros(2, dtype=torch.float64, device=env.device)
        self._episode_count = 0
        self._last_update_step = env.common_step_counter
        self._tracking_scores = torch.zeros_like(self._reward_sum)

    def __call__(
        self, env, env_ids, command_name="base_velocity",
        linear_reward="track_lin_vel_xy_exp", angular_reward="track_ang_vel_z_exp",
        linear_threshold=0.8, angular_threshold=0.85, expansion_step=0.2,
        max_range_x=(-1.0, 2.0), max_range_yaw=(-1.5, 1.5),
        restore_yaw_range=True,
    ):
        ids = torch.arange(env.episode_length_buf.numel(), device=env.device)[env_ids]
        ids = ids[env.episode_length_buf[ids] > 0]
        if ids.numel():
            for index, name in enumerate((linear_reward, angular_reward)):
                weight = env.reward_manager.get_term_cfg(name).weight
                if weight <= 0:
                    raise ValueError(f"Command curriculum requires a positive {name} weight")
                # Episode sums already contain weight * dt. Full episode duration
                # in the denominator prevents early failures from looking successful.
                rewards = env.reward_manager._episode_sums[name][ids].double()
                self._reward_sum[index] += rewards.sum() / (weight * env.max_episode_length_s)
            self._episode_count += ids.numel()

        elapsed = env.common_step_counter - self._last_update_step
        if ids.numel() and self._episode_count and elapsed >= env.max_episode_length:
            self._tracking_scores = self._reward_sum / self._episode_count
            ranges = self.command.cfg.ranges
            for score, threshold, name, limit in zip(
                self._tracking_scores.tolist(), (linear_threshold, angular_threshold),
                ("lin_vel_x", "ang_vel_z"), (max_range_x, max_range_yaw),
            ):
                low, high = getattr(ranges, name)
                if score > threshold and (low, high) != (0.0, 0.0):
                    setattr(ranges, name, (max(limit[0], low - expansion_step),
                                           min(limit[1], high + expansion_step)))
            self._reward_sum.zero_()
            self._episode_count = 0
            self._last_update_step = env.common_step_counter

        ranges = self.command.cfg.ranges
        return {
            "x_min": ranges.lin_vel_x[0], "x_max": ranges.lin_vel_x[1],
            "y_min": ranges.lin_vel_y[0], "y_max": ranges.lin_vel_y[1],
            "yaw_min": ranges.ang_vel_z[0], "yaw_max": ranges.ang_vel_z[1],
            "linear_tracking": float(self._tracking_scores[0]),
            "angular_tracking": float(self._tracking_scores[1]),
        }

    def state_dict(self):
        return {
            "version": 1,
            "ranges": {name: tuple(getattr(self.command.cfg.ranges, name))
                       for name in ("lin_vel_x", "ang_vel_z")},
            "reward_sum": self._reward_sum.detach().cpu().clone(),
            "episode_count": self._episode_count,
            "tracking_scores": self._tracking_scores.detach().cpu().clone(),
            "steps_since_update": min(self._env.max_episode_length,
                                      self._env.common_step_counter - self._last_update_step),
        }

    def load_state_dict(self, state):
        if state.get("version") != 1:
            raise ValueError("Unsupported velocity command curriculum checkpoint version")
        for name, limit in (
            ("lin_vel_x", self.cfg.params.get("max_range_x", (-1.0, 2.0))),
            ("ang_vel_z", self.cfg.params.get("max_range_yaw", (-1.5, 1.5))),
        ):
            low, high = state["ranges"][name]
            if not all(math.isfinite(value) for value in (low, high)) or not low <= 0 <= high:
                raise ValueError(f"Invalid saved command range for {name}")
            if name == 'ang_vel_z' and not self.cfg.params.get('restore_yaw_range', True):
                continue
            if getattr(self.command.cfg.ranges, name) != (0.0, 0.0):
                setattr(self.command.cfg.ranges, name, (max(limit[0], low), min(limit[1], high)))
        self._reward_sum.copy_(state["reward_sum"].to(self._reward_sum))
        self._tracking_scores.copy_(state["tracking_scores"].to(self._tracking_scores))
        self._episode_count = int(state["episode_count"])
        elapsed = min(max(int(state["steps_since_update"]), 0), self._env.max_episode_length)
        self._last_update_step = self._env.common_step_counter - elapsed
