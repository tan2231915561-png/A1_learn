"""AMP 奖励集中配置 — 唯一的奖励权重来源。

修改奖励只需要改这个文件中的字典，然后确认验证测试通过。
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


AMP_FLAT_REWARDS: dict[str, dict[str, Any]] = {
    "track_lin_vel_xy_exp": {"weight": 50.0, "std": 0.25},
    "track_ang_vel_z_exp": {"weight": 16.67, "std": 0.25},
    # Reference project: ALL penalties zero, style from AMP only
    "flat_orientation_l2": {"weight": 0.0},
    "ang_vel_xy_l2": {"weight": 0.0},
    "lin_vel_z_l2": {"weight": 0.0},
    "base_height_l2": {"weight": 0.0},
    "action_rate_l2": {"weight": 0.0},
    "action_smoothness": {"weight": 0.0},
    "dof_acc_l2": {"weight": 0.0},
    "joint_power": {"weight": 0.0},
    "power_distribution": {"weight": 0.0},
    "lateral_vel_penalty": {"weight": 0.0},
    "dof_pos_limits": {"weight": 0.0},
    "dreamwaq_foot_clearance": {"weight": 0.0},
    "hip_joint_deviation": {"weight": 0.0},
    "standing_hip_joint_deviation": {"weight": 0.0},
}




AMP_FLAT_FULL_TASK_REWARDS: dict[str, dict[str, Any]] = {
    # Match the reference project's flat velocity-tracking scale.
    "track_lin_vel_xy_exp": {"weight": 1.5, "std": 0.5},
    "track_ang_vel_z_exp": {"weight": 0.75, "std": 0.5},
    # Re-enable the task terms that are instantiated by the A1 flat config.
    "lin_vel_z_l2": {"weight": -2.0},
    "ang_vel_xy_l2": {"weight": -0.05},
    "flat_orientation_l2": {"weight": -0.2},
    "action_rate_l2": {"weight": -0.01},
    "dof_torques_l2": {"weight": -1.0e-4},
    "dof_acc_l2": {"weight": -2.5e-7},
    "dof_pos_limits": {"weight": -2.0},
    "base_height_l2": {"weight": -1.0},
    "joint_power": {"weight": -2.0e-5},
    "action_smoothness": {"weight": -0.01},
    "power_distribution": {"weight": -1.0e-5},
    "dreamwaq_foot_clearance": {"weight": -0.5},
    "paper_non_foot_collision": {"weight": -1.0},
    "stumble": {"weight": -0.5},
    "rear_hip_limit": {"weight": -1.0},
    # These terms remain disabled when the config does not instantiate them.
    "lateral_vel_penalty": {"weight": 0.0},
    "hip_joint_deviation": {"weight": 0.0},
    "standing_hip_joint_deviation": {"weight": 0.0},
}

AMP_FLAT_FULL_TASK_NO_HEIGHT_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_FULL_TASK_REWARDS,
    "base_height_l2": {"weight": 0.0},
}

AMP_FLAT_FULL_TASK_NO_CLEARANCE_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_FULL_TASK_REWARDS,
    "dreamwaq_foot_clearance": {"weight": 0.0},
}

AMP_FLAT_GO2_CALIBRATED_NO_CLEARANCE_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_FULL_TASK_NO_CLEARANCE_REWARDS,
    "track_lin_vel_xy_exp": {"weight": 1.0, "std": 0.25},
    "track_ang_vel_z_exp": {"weight": 0.5, "std": 0.25},
    # Calibrated AMP configs pair this legacy log tag with finite_base_height_l1.
    "base_height_l2": {"weight": -5.0},
}

AMP_FLAT_GO2_CALIBRATED_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_GO2_CALIBRATED_NO_CLEARANCE_REWARDS,
    "dreamwaq_foot_clearance": {"weight": -0.5},
}

AMP_FLAT_STABILITY_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_GO2_CALIBRATED_REWARDS,
    "flat_orientation_l2": {"weight": -0.8},
    "ang_vel_xy_l2": {"weight": -0.10},
    "lateral_vel_penalty": {"weight": -0.25},
}

AMP_FLAT_STABILITY_STRONG_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_STABILITY_REWARDS,
    "flat_orientation_l2": {"weight": -1.2},
    "ang_vel_xy_l2": {"weight": -0.15},
    "lateral_vel_penalty": {"weight": -0.50},
}

AMP_FLAT_STABILITY_STRONGER_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_STABILITY_STRONG_REWARDS,
    "flat_orientation_l2": {"weight": -1.8},
    "ang_vel_xy_l2": {"weight": -0.25},
    "lateral_vel_penalty": {"weight": -0.75},
    "dreamwaq_foot_clearance": {"weight": -0.75},
    "yaw_hold_low_speed_l2": {"weight": -0.25},
}

AMP_FLAT_STABILITY_TIGHT_TRACKING_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_STABILITY_STRONGER_REWARDS,
    "track_lin_vel_xy_exp": {"weight": 1.0, "std": 0.20},
    "lateral_vel_penalty": {"weight": -1.5},
}

AMP_FLAT_STABILITY_LATERAL_TRACKING_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_STABILITY_TIGHT_TRACKING_REWARDS,
    "track_lin_vel_xy_exp": {"weight": 1.0, "std": 0.20, "std_y": 0.15},
}

AMP_FLAT_STABILITY_ANGULAR_LATERAL_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_STABILITY_LATERAL_TRACKING_REWARDS,
    "ang_vel_xy_l2": {"weight": -0.40},
    "lateral_vel_penalty": {"weight": -3.0},
}

AMP_FLAT_STABILITY_LATERAL_STRONGER_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_STABILITY_ANGULAR_LATERAL_REWARDS,
    "lateral_vel_penalty": {"weight": -4.5},
}

AMP_FLAT_STABILITY_YAW_HOLD_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_STABILITY_LATERAL_STRONGER_REWARDS,
    # Apply only when commanded yaw is zero; intentional turns remain available.
    "yaw_hold_no_command_l2": {"weight": -2.0},
}

AMP_TERRAIN_GO2_ADAPTIVE_24000_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_STABILITY_YAW_HOLD_REWARDS,
    # Keep the flat checkpoint's tracking and height behavior while allowing
    # the body to pitch/roll when negotiating a stair edge.
    "flat_orientation_l2": {"weight": -0.5},
    "ang_vel_xy_l2": {"weight": -0.10},
    "lateral_vel_penalty": {"weight": 0.0},
    "paper_non_foot_collision": {"weight": -0.25},
}

AMP_TERRAIN_STUMBLE025_TRACKING120_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_TERRAIN_GO2_ADAPTIVE_24000_REWARDS,
    "track_lin_vel_xy_exp": {"weight": 1.2, "std": 0.20, "std_y": 0.15},
    "track_ang_vel_z_exp": {"weight": 0.6, "std": 0.25},
    "stumble": {"weight": -0.25},
}

AMP_TERRAIN_GO2_TRACKING_NO_HIP_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_TERRAIN_STUMBLE025_TRACKING120_REWARDS,
    # Go2 divides squared velocity error by tracking_sigma=0.25.
    # IsaacLab divides by std**2, so the equivalent width is 0.5.
    "track_lin_vel_xy_exp": {"weight": 1.0, "std": 0.5, "std_y": 0.5},
    "track_ang_vel_z_exp": {"weight": 0.5, "std": 0.5},
}

AMP_FLAT_FULL_TASK_NO_HEIGHT_NO_CLEARANCE_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_FULL_TASK_NO_HEIGHT_REWARDS,
    "dreamwaq_foot_clearance": {"weight": 0.0},
}

AMP_FLAT_FULL_TASK_NO_HEIGHT_NO_CLEARANCE_LATERAL_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_FULL_TASK_NO_HEIGHT_NO_CLEARANCE_REWARDS,
    "lateral_vel_penalty": {"weight": -0.5},
}

AMP_MIXED_REWARDS: dict[str, dict[str, Any]] = {
    # 正向追踪
    "track_lin_vel_xy_exp": {"weight": 50.0, "std": 0.25},
    "track_ang_vel_z_exp": {"weight": 16.67, "std": 0.25},
    # 姿态（中等，地形需要倾斜）
    "flat_orientation_l2": {"weight": -0.5},
    "ang_vel_xy_l2": {"weight": -0.10},
    # 垂直稳定（中等，楼梯需要垂直运动）
    "lin_vel_z_l2": {"weight": -3.0},
    "base_height_l2": {"weight": -1.5},
    # 平滑性
    "action_rate_l2": {"weight": 0.0},
    "action_smoothness": {"weight": 0.0},
    "dof_acc_l2": {"weight": 0.0},
    # 能量
    "joint_power": {"weight": 0.0},
    "power_distribution": {"weight": 0.0},
    # 横向
    "lateral_vel_penalty": {"weight": -0.5},
    # 已禁用
    "dof_pos_limits": {"weight": 0.0},
    "dreamwaq_foot_clearance": {"weight": 0.0},
    "hip_joint_deviation": {"weight": 0.0},
    "standing_hip_joint_deviation": {"weight": 0.0},
}



REWARD_PROFILES: dict[str, dict[str, dict[str, Any]]] = {
    "flat_style": AMP_FLAT_REWARDS,
    "flat_full_task": AMP_FLAT_FULL_TASK_REWARDS,
    "flat_full_task_no_height": AMP_FLAT_FULL_TASK_NO_HEIGHT_REWARDS,
    "flat_full_task_no_clearance": AMP_FLAT_FULL_TASK_NO_CLEARANCE_REWARDS,
    "flat_go2_calibrated_no_clearance": AMP_FLAT_GO2_CALIBRATED_NO_CLEARANCE_REWARDS,
    "flat_go2_calibrated": AMP_FLAT_GO2_CALIBRATED_REWARDS,
    "flat_stability": AMP_FLAT_STABILITY_REWARDS,
    "flat_stability_strong": AMP_FLAT_STABILITY_STRONG_REWARDS,
    "flat_stability_stronger": AMP_FLAT_STABILITY_STRONGER_REWARDS,
    "flat_stability_tight_tracking": AMP_FLAT_STABILITY_TIGHT_TRACKING_REWARDS,
    "flat_stability_lateral_tracking": AMP_FLAT_STABILITY_LATERAL_TRACKING_REWARDS,
    "flat_stability_angular_lateral": AMP_FLAT_STABILITY_ANGULAR_LATERAL_REWARDS,
    "flat_stability_lateral_stronger": AMP_FLAT_STABILITY_LATERAL_STRONGER_REWARDS,
    "flat_stability_yaw_hold": AMP_FLAT_STABILITY_YAW_HOLD_REWARDS,
    "terrain_go2_adaptive_24000": AMP_TERRAIN_GO2_ADAPTIVE_24000_REWARDS,
    "terrain_stumble025_tracking120": AMP_TERRAIN_STUMBLE025_TRACKING120_REWARDS,
    "terrain_go2_tracking_no_hip": AMP_TERRAIN_GO2_TRACKING_NO_HIP_REWARDS,
    "terrain_go2_tracking_no_hip_lin120": {
        **AMP_TERRAIN_GO2_TRACKING_NO_HIP_REWARDS,
        "track_lin_vel_xy_exp": {"weight": 1.2, "std": 0.5, "std_y": 0.5},
    },
    "terrain_go2_tracking_no_hip_lin144": {
        **AMP_TERRAIN_GO2_TRACKING_NO_HIP_REWARDS,
        "track_lin_vel_xy_exp": {"weight": 1.44, "std": 0.5, "std_y": 0.5},
    },
    "flat_full_task_no_height_no_clearance": AMP_FLAT_FULL_TASK_NO_HEIGHT_NO_CLEARANCE_REWARDS,
    "flat_full_task_no_height_no_clearance_lateral": AMP_FLAT_FULL_TASK_NO_HEIGHT_NO_CLEARANCE_LATERAL_REWARDS,
    "mixed": AMP_MIXED_REWARDS,
}


def get_reward_profile(name: str) -> dict[str, dict[str, Any]]:
    """Return an isolated copy of a named reward profile."""
    profile_name = str(name).strip().lower()
    try:
        return deepcopy(REWARD_PROFILES[profile_name])
    except KeyError as exc:
        valid = ", ".join(sorted(REWARD_PROFILES))
        raise ValueError(f"Unknown reward profile {name!r}; valid profiles: {valid}") from exc


def apply_reward_profile(cfg, name: str) -> None:
    """Apply a named reward profile to an environment config."""
    apply_reward_weights(cfg, get_reward_profile(name))


def apply_reward_weights(cfg, reward_config: dict[str, dict[str, Any]]) -> None:
    """Apply centralized reward weights to an env config as the FINAL step.

    Must be called at the very end of __post_init__() so no parent
    class can override these values afterwards.
    """
    for name, params in reward_config.items():
        term = getattr(cfg.rewards, name, None)
        if term is None:
            continue
        term.weight = params["weight"]
        if hasattr(term, "params") and term.params is not None:
            for param_name in ("std", "std_y"):
                if param_name in params:
                    term.params[param_name] = params[param_name]
