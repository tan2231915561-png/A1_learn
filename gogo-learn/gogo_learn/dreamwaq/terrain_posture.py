"""Soft posture costs for simple terrain, with explicit recovery freedom.

The environment adapters deliberately leave actions and motor dynamics untouched.
All costs are unweighted; RewardManager applies the configured weight and dt.
"""
from __future__ import annotations

import math

import torch


def simple_terrain_mask(env) -> torch.Tensor:
    terrain = env.scene.terrain
    if terrain.cfg.terrain_type == 'plane':
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    generator = terrain.cfg.terrain_generator
    if generator is None or not generator.curriculum:
        raise ValueError('Posture terrain selection requires plane or curriculum terrain')
    columns = getattr(env, '_posture_simple_columns', None)
    if columns is None:
        names = list(generator.sub_terrains)
        proportions = torch.tensor([t.proportion for t in generator.sub_terrains.values()], device=env.device)
        cumulative = (proportions / proportions.sum()).cumsum(0)
        positions = torch.arange(generator.num_cols, device=env.device) / generator.num_cols + .001
        labels = torch.searchsorted(cumulative, positions, right=True).clamp(max=len(names) - 1)
        simple = torch.tensor([name in ('flat', 'random_rough') for name in names], device=env.device)
        columns = env._posture_simple_columns = simple[labels]
    return columns[terrain.terrain_types.long()]


def mark_posture_push(env, env_ids, grace_seconds: float = 1.0) -> None:
    until = getattr(env, '_posture_recovery_until', None)
    if until is None:
        until = env._posture_recovery_until = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    ids = slice(None) if env_ids is None else env_ids
    until[ids] = env.common_step_counter + math.ceil(grace_seconds / env.step_dt)


def push_with_posture_grace(env, env_ids, velocity_range, grace_seconds: float = 1.0):
    """Apply the original robot push, adding only a reward-recovery grace timer."""
    from isaaclab.envs.mdp.events import push_by_setting_velocity

    push_by_setting_velocity(env, env_ids, velocity_range)
    mark_posture_push(env, env_ids, grace_seconds)


def recovery_gate(
    env, asset_cfg, *, use_tilt_gate: bool = True, use_vertical_velocity_gate: bool = True,
) -> torch.Tensor:
    """Keep posture defaults; allow individual costs to select recovery components."""
    data = env.scene[asset_cfg.name].data
    gate = ((3. - data.root_ang_vel_b[:, :2].norm(dim=1)) / 2.).clamp(0., 1.)
    if use_tilt_gate:
        upright = -data.projected_gravity_b[:, 2]
        low, high = math.cos(math.radians(30.)), math.cos(math.radians(15.))
        tilt_gate = ((upright - low) / (high - low)).clamp(0., 1.)
        gate = torch.minimum(gate, tilt_gate)
    if use_vertical_velocity_gate:
        vertical_gate = ((1. - data.root_lin_vel_b[:, 2].abs()) / .7).clamp(0., 1.)
        gate = torch.minimum(gate, vertical_gate)
    gate = gate * (env.episode_length_buf * env.step_dt >= .75)
    until = getattr(env, '_posture_recovery_until', None)
    if until is not None:
        gate = gate * (env.common_step_counter >= until)
    return gate


def _posture_gate(env, asset_cfg):
    return simple_terrain_mask(env).to(dtype=torch.float32) * recovery_gate(env, asset_cfg)


def _height_measurement(env, asset_cfg, sensor_cfg):
    root_z = env.scene[asset_cfg.name].data.root_pos_w[:, 2]
    ray_z = env.scene[sensor_cfg.name].data.ray_hits_w[..., 2]
    finite = torch.isfinite(ray_z)
    count = finite.sum(-1)
    ground = torch.where(finite, ray_z, 0.).sum(-1) / count.clamp_min(1)
    return root_z - ground, count > 0


def _capture_posture_snapshot(env, asset_cfg, tolerance: float = .20):
    """Diagnostics remain available when hip posture has no reward weight."""
    data = env.scene[asset_cfg.name].data
    error = (data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]).abs()
    recovery = recovery_gate(env, asset_cfg)
    simple = simple_terrain_mask(env)
    gate = simple * recovery
    # Capture before automatic resets or command resampling alter this transition.
    env._posture_snapshot = {
        'hip_excess': (error > tolerance).any(-1), 'simple': simple,
        'gate': gate, 'recovery': recovery,
        'command': env.command_manager.get_command('base_velocity').clone(),
    }
    return error, gate


def hip_excess_penalty(env, asset_cfg, tolerance: float = .20, scale: float = .20):
    error, gate = _capture_posture_snapshot(env, asset_cfg, tolerance)
    return ((error - tolerance).clamp_min(0.) / scale).square().mean(-1) * gate


def low_height_penalty(env, asset_cfg, sensor_cfg, min_height: float = .30, scale: float = .05,
                       hip_asset_cfg=None):
    if hip_asset_cfg is not None:
        _capture_posture_snapshot(env, hip_asset_cfg)
    height, valid = _height_measurement(env, asset_cfg, sensor_cfg)
    env._posture_height_snapshot = (height, valid, min_height)
    error = ((min_height - height).clamp_min(0.) / scale).square()
    return torch.where(valid, error * _posture_gate(env, asset_cfg), 0.)


def adaptive_height_l2(env, target_height, asset_cfg, sensor_cfg):
    height, valid = _height_measurement(env, asset_cfg, sensor_cfg)
    error = (height - target_height).square()
    # With weight -10: complex/recovery stays -5, stable simple stays -10.
    return torch.where(valid, error * (.5 + .5 * _posture_gate(env, asset_cfg)), 0.)


def adaptive_orientation_l2(env, asset_cfg, complex_scale: float = .5):
    """Allow complex-terrain tilt while preserving simple/recovery costs."""
    if not 0. <= float(complex_scale) <= 1.:
        raise ValueError('complex_scale must be finite and within [0, 1]')
    error = env.scene[asset_cfg.name].data.projected_gravity_b[:, :2].square().sum(-1)
    factor = torch.where(simple_terrain_mask(env),
                         .5 + .5 * _posture_gate(env, asset_cfg), float(complex_scale))
    return error * factor


def adaptive_ang_vel_xy_l2(env, asset_cfg):
    error = env.scene[asset_cfg.name].data.root_ang_vel_b[:, :2].square().sum(-1)
    return error * (.5 + .5 * _posture_gate(env, asset_cfg))


def posture_diagnostics(env):
    """One pre-reset batch snapshot per PPO rollout; absent groups have count=0."""
    if env.common_step_counter % 24 or not hasattr(env, '_posture_snapshot'):
        return {}
    snap = env._posture_snapshot
    height, valid, floor = env._posture_height_snapshot
    command = snap['command']
    groups = {'forward': command[:, 0] > .1, 'backward': command[:, 0] < -.1,
              'turn': (command[:, 0].abs() <= .1) & (command[:, 2].abs() > .1)}
    log = {'Posture/recovery_fraction': (snap['recovery'] < 1.).float().mean(),
           'Posture/added_gate_mean': snap['gate'].mean(),
           'Posture/complex/added_gate_max': torch.where(~snap['simple'], snap['gate'], 0.).max()}
    for terrain, terrain_mask in (('simple', snap['simple']), ('complex', ~snap['simple'])):
        for name, command_mask in groups.items():
            mask = terrain_mask & command_mask
            height_mask = mask & valid
            prefix = f'Posture/{terrain}/{name}/'
            log[prefix + 'count'] = mask.sum().float()
            log[prefix + 'height_valid_count'] = height_mask.sum().float()
            log[prefix + 'height_mean'] = torch.where(height_mask, height, 0.).sum() / height_mask.sum().clamp_min(1)
            log[prefix + 'low_height_fraction'] = (height_mask & (height < floor)).sum() / height_mask.sum().clamp_min(1)
            log[prefix + 'hip_excess_fraction'] = (mask & snap['hip_excess']).sum() / mask.sum().clamp_min(1)
    return log
