"""Stable rough-terrain traversal commands and episode progress diagnostics."""

from __future__ import annotations

import torch

from gogo_learn.dreamwaq.terrain_progress import traversal_outcome
from .categorical_velocity_command import CategoricalVelocityCommand
from .velocity_command_sampling import sample_velocity_categories


class TerrainTraversalCommand(CategoricalVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        terrain = env.scene.terrain
        generator = terrain.cfg.terrain_generator
        self.terrain_names = list(generator.sub_terrains)
        proportions = torch.tensor([t.proportion for t in generator.sub_terrains.values()], device=self.device)
        cumulative = torch.cumsum(proportions / proportions.sum(), dim=0)
        columns = torch.arange(generator.num_cols, device=self.device) / generator.num_cols + 0.001
        self.column_labels = torch.searchsorted(cumulative, columns, right=True)
        self.start_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self.direction_xy = torch.zeros_like(self.start_xy)
        self.nominal_speed = torch.zeros(self.num_envs, device=self.device)
        self.traversal = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._sample_count = torch.zeros(self.num_envs, device=self.device)
        self._last_sample_step = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._sums = torch.zeros(self.num_envs, 3, device=self.device)
        self._completed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._recent = torch.zeros(self.num_envs, 9, device=self.device)
        self._contact_ids, _ = env.scene.sensors["contact_forces"].find_bodies(
            ["trunk", ".*_thigh", ".*_calf"]
        )

    def _labels(self):
        return self.column_labels[self._env.scene.terrain.terrain_types.long()]

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        rough = self._labels()[ids] != self.terrain_names.index("flat")
        traversal = rough & (torch.rand(len(ids), device=self.device) < 0.8)
        selected = ids[traversal]
        if selected.numel():
            command, _ = sample_velocity_categories(
                selected.numel(), device=self.device,
                lin_vel_x=self.cfg.ranges.lin_vel_x, lin_vel_y=self.cfg.ranges.lin_vel_y,
                ang_vel_z=self.cfg.ranges.ang_vel_z,
                min_abs_x=0.25, min_abs_y=0.25, min_abs_yaw=0.12,
                probabilities=(0.0, 0.65, 0.15, 0.0, 0.20, 0.0),
            )
            self.vel_command_b[selected] = command
            self.is_standing_env[selected] = False
        # Avoid a resample on the final physics step from float32 countdown error.
        self.time_left[ids[rough]] = float(self._env.cfg.episode_length_s) + 2 * self._env.step_dt
        self.traversal[ids] = traversal
        self.start_xy[ids] = self.robot.data.root_pos_w[ids, :2]
        self.nominal_speed[ids] = self.vel_command_b[ids, :2].norm(dim=1)
        q = self.robot.data.root_quat_w[ids]
        yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2].square() + q[:, 3].square()))
        direction_b = self.vel_command_b[ids, :2] / self.nominal_speed[ids].unsqueeze(1).clamp_min(1.0e-6)
        self.direction_xy[ids, 0] = torch.cos(yaw) * direction_b[:, 0] - torch.sin(yaw) * direction_b[:, 1]
        self.direction_xy[ids, 1] = torch.sin(yaw) * direction_b[:, 0] + torch.cos(yaw) * direction_b[:, 1]

    def _record_samples(self, ids):
        steps = self._env.episode_length_buf[ids]
        fresh = (steps > 0) & (steps != self._last_sample_step[ids])
        ids = ids[fresh]
        command = self.vel_command_b[ids]
        self._sums[ids, 0] += (command[:, :2] - self.robot.data.root_lin_vel_b[ids, :2]).norm(dim=1)
        self._sums[ids, 1] += (command[:, 2] - self.robot.data.root_ang_vel_b[ids, 2]).abs()
        forces = self._env.scene.sensors["contact_forces"].data.net_forces_w_history[ids][:, :, self._contact_ids, :]
        self._sums[ids, 2] += (forces.norm(dim=-1).amax(dim=1) > 0.1).any(dim=1).float()
        self._sample_count[ids] += 1
        self._last_sample_step[ids] = steps[fresh]

    def _update_metrics(self):
        self._record_samples(torch.arange(self.num_envs, device=self.device))
        divisor = self._sample_count.clamp_min(1)
        self.metrics["error_vel_xy"][:] = self._sums[:, 0] / divisor
        self.metrics["error_vel_yaw"][:] = self._sums[:, 1] / divisor

    def completed_outcomes(self, ids):
        self._record_samples(ids)
        active = self._env.episode_length_buf[ids] > 0
        elapsed = self._env.episode_length_buf[ids] * self._env.step_dt
        progress = ((self.robot.data.root_pos_w[ids, :2] - self.start_xy[ids]) * self.direction_xy[ids]).sum(dim=1)
        outcome = traversal_outcome(
            progress=progress, expected_distance=self.nominal_speed[ids] * elapsed,
            eligible=self.traversal[ids], active=active,
            terminated=self._env.reset_terminated[ids].bool(), timed_out=self._env.reset_time_outs[ids].bool(),
            crossing_distance=float(self._env.scene.terrain.cfg.terrain_generator.size[0]) / 2,
        )
        flat = self._labels()[ids] == self.terrain_names.index("flat")
        distance = (self.robot.data.root_pos_w[ids, :2] - self._env.scene.env_origins[ids, :2]).norm(dim=1)
        outcome["promote"] |= flat & active & self._env.reset_time_outs[ids].bool() & ~self._env.reset_terminated[ids].bool() & (distance > 4.0)
        values = torch.stack((
            self.traversal[ids].float(), outcome["promote"].float(), outcome["demote"].float(),
            outcome["stalled"].float(), outcome["failed"].float(), progress,
            self._sums[ids, 0] / self._sample_count[ids].clamp_min(1),
            self._sums[ids, 1] / self._sample_count[ids].clamp_min(1),
            self._sums[ids, 2] / self._sample_count[ids].clamp_min(1),
        ), dim=1)
        self._recent[ids[active]] = values[active]
        self._completed[ids[active]] = True
        self.metrics["error_vel_xy"][ids] = values[:, 6]
        self.metrics["error_vel_yaw"][ids] = values[:, 7]
        return outcome

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._sums[ids] = 0
        self._sample_count[ids] = 0
        self._last_sample_step[ids] = -1
        result = super().reset(ids)
        labels = self._labels()
        levels = self._env.scene.terrain.terrain_levels
        completed_ids = ids[self._completed[ids]]
        self._completed[ids] = False
        names, values = [], []
        stat_names = ("eligible_fraction", "promotion_rate", "demotion_rate", "stall_rate", "fall_rate", "progress_m", "xy_error_mps", "yaw_error_radps", "contact_step_fraction")
        for label, terrain_name in enumerate(self.terrain_names):
            mask = labels == label
            completed = completed_ids[labels[completed_ids] == label]
            prefix = f"terrain/{terrain_name}/"
            names.append(prefix + "mean_level")
            values.append((levels.float() * mask).sum() / mask.sum().clamp_min(1))
            if completed.numel():
                # Keep per-episode tensors so the runner averages episodes, not reset batches.
                for index, name in enumerate(stat_names):
                    result[prefix + name] = self._recent[completed, index].clone()
                eligible = completed[self._recent[completed, 0] > 0.5]
                if eligible.numel():
                    result[prefix + "traversal_success_rate"] = self._recent[eligible, 1].clone()
            for level in range(10):
                names.append(prefix + f"level_{level}_fraction")
                values.append(((levels == level) & mask).sum().float() / mask.sum().clamp_min(1))
        result.update(zip(names, torch.stack(values).detach().cpu().tolist()))
        return result


def terrain_traversal_curriculum(env, env_ids):
    terrain = env.scene.terrain
    if not getattr(env, "_gogo_public_like_terrain_curriculum_started", False):
        env._gogo_public_like_terrain_curriculum_started = True
        return terrain.terrain_levels.float().mean()
    if not hasattr(env, "reset_terminated") or not hasattr(env, "reset_time_outs"):
        return terrain.terrain_levels.float().mean()
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    command = env.command_manager.get_term("base_velocity")
    outcome = command.completed_outcomes(ids)
    terrain.update_env_origins(ids, outcome["promote"], outcome["demote"])
    return terrain.terrain_levels.float().mean()
