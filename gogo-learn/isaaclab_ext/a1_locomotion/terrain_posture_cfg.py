"""Opt-in reward wiring for the simple-terrain posture pilot."""
from isaaclab.managers import RewardTermCfg, SceneEntityCfg

from gogo_learn.dreamwaq import terrain_posture as posture


def disable_hip_penalties(cfg):
    """Remove explicit hip-posture objectives while retaining general limits."""
    for name in ('posture_hip_excess', 'rear_hip_limit', 'hip_joint_deviation',
                 'standing_hip_joint_deviation', 'pace_hip_abduction_symmetry'):
        if hasattr(cfg.rewards, name):
            setattr(cfg.rewards, name, None)


def apply_terrain_posture(cfg):
    robot = SceneEntityCfg('robot')
    scanner = SceneEntityCfg('base_height_scanner')
    hips = SceneEntityCfg('robot', joint_names=[f'{leg}_hip_joint' for leg in ('FL', 'FR', 'RL', 'RR')],
                          preserve_order=True)
    cfg.terrain_posture_enabled = True
    cfg.rewards.rear_hip_limit = None
    cfg.rewards.base_height_l2.func = posture.adaptive_height_l2
    cfg.rewards.base_height_l2.weight = -10.
    cfg.rewards.base_height_l2.params = {'target_height': .314, 'asset_cfg': robot, 'sensor_cfg': scanner}
    cfg.rewards.flat_orientation_l2.func = posture.adaptive_orientation_l2
    cfg.rewards.flat_orientation_l2.weight = -1.
    cfg.rewards.flat_orientation_l2.params = {'asset_cfg': robot}
    cfg.rewards.ang_vel_xy_l2.func = posture.adaptive_ang_vel_xy_l2
    cfg.rewards.ang_vel_xy_l2.weight = -.6
    cfg.rewards.ang_vel_xy_l2.params = {'asset_cfg': robot}
    cfg.rewards.posture_hip_excess = RewardTermCfg(
        func=posture.hip_excess_penalty, weight=-1., params={'asset_cfg': hips, 'tolerance': .20, 'scale': .20})
    cfg.rewards.posture_low_height = RewardTermCfg(
        func=posture.low_height_penalty, weight=-.75,
        params={'asset_cfg': robot, 'sensor_cfg': scanner, 'min_height': .30, 'scale': .05,
                'hip_asset_cfg': hips})
    cfg.events.push_robot.func = posture.push_with_posture_grace
    cfg.events.push_robot.params = {**cfg.events.push_robot.params, 'grace_seconds': 1.}
