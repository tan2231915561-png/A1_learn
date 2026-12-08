"""DreamWaQ task variants backed by a manifest-bound official PACE A1 motor model."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from isaaclab.utils import configclass

from .env_cfg import (
    GogoA1DreamWaQFlatStartEnvCfg,
    GogoA1DreamWaQFlatStartEnvCfg_PLAY,
    GogoA1DreamWaQForwardEnvCfg,
    GogoA1DreamWaQMidRoughEnvCfg,
    GogoA1DreamWaQRoughGeoEnvCfg,
)
from .pace_manifest_actuator_cfg import load_fitted_a1_actuator


PACE_SIM_DT = 0.002
PACE_CONTROL_DECIMATION = 10


def _required_environment_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"required environment variable is not set: {name}")
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise ValueError(f"required path does not exist for {name}: {path}")
    return path


def _apply_pace_fitted_actuator(cfg: Any) -> None:
    """用授权 PACE 拟合结果替换 A1 电机，并锁定训练时序。"""

    actuator, evidence = load_fitted_a1_actuator(
        _required_environment_path("A1_PACE_FIT_MANIFEST"),
        pace_repository_root=_required_environment_path("A1_PACE_REPOSITORY_ROOT"),
    )
    cfg.scene.robot.actuators = {"base_legs": actuator}
    # PACE 延迟以 2 ms 物理步为单位在电机内部处理；此处不能再叠加外部延迟。
    cfg.sim.dt = PACE_SIM_DT
    cfg.decimation = PACE_CONTROL_DECIMATION
    cfg.sim.render_interval = cfg.decimation
    if getattr(cfg.scene, "height_scanner", None) is not None:
        cfg.scene.height_scanner.update_period = cfg.decimation * cfg.sim.dt
    if getattr(cfg.scene, "contact_forces", None) is not None:
        cfg.scene.contact_forces.update_period = cfg.sim.dt
    cfg.events.actuator_gains = None
    cfg.pace_fit_manifest_path = str(evidence.fit_manifest_path)
    cfg.pace_fit_manifest_sha256 = evidence.fit_manifest_sha256
    cfg.pace_mean_path = str(evidence.mean_path)
    cfg.pace_mean_sha256 = evidence.mean_sha256


def _apply_pace_terrain_play_settings(cfg: Any, *, grid_size: int) -> None:
    """保留复杂地形用于观察，但关闭训练课程和随机扰动。"""

    cfg.scene.num_envs = 50
    cfg.scene.env_spacing = 2.5
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.scene.terrain.terrain_generator.num_rows = grid_size
    cfg.scene.terrain.terrain_generator.num_cols = grid_size
    cfg.scene.terrain.terrain_generator.curriculum = False
    cfg.curriculum.terrain_levels = None
    cfg.observations.policy.enable_corruption = False
    cfg.observations.critic.enable_corruption = False
    cfg.events.base_external_force_torque = None
    cfg.events.push_robot = None


@configclass
class GogoA1PaceDreamWaQFlatStartEnvCfg(GogoA1DreamWaQFlatStartEnvCfg):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_pace_fitted_actuator(self)


@configclass
class GogoA1PaceDreamWaQFlatStartFixedScaleEnvCfg(GogoA1PaceDreamWaQFlatStartEnvCfg):
    """FlatStart ablation using the conventional Legged-Gym fixed observation scales."""

    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        for group in (self.observations.policy, self.observations.critic):
            group.base_ang_vel.scale = 0.25
            group.projected_gravity.scale = 1.0
            group.velocity_commands.scale = (2.0, 2.0, 0.25)
            group.joint_pos.scale = 1.0
            group.joint_vel.scale = 0.05
            group.actions.scale = 1.0
        self.observations.critic.base_lin_vel.scale = 2.0
        self.observations.critic.height_scan.scale = 5.0
        _apply_pace_fitted_actuator(self)


@configclass
class GogoA1PaceDreamWaQFlatStartEnvCfg_PLAY(GogoA1DreamWaQFlatStartEnvCfg_PLAY):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_pace_fitted_actuator(self)


@configclass
class GogoA1PaceDreamWaQFlatStartNominalPlayEnvCfg(GogoA1PaceDreamWaQFlatStartEnvCfg_PLAY):
    """Deterministic FlatStart environment for checkpoint diagnosis and comparison."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        self.events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
        self.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        self.events.actuator_gains = None
        if getattr(self.events, "base_com", None) is not None:
            self.events.base_com = None


@configclass
class GogoA1PaceDreamWaQForwardEnvCfg(GogoA1DreamWaQForwardEnvCfg):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_pace_fitted_actuator(self)


@configclass
class GogoA1PaceDreamWaQForwardEnvCfg_PLAY(GogoA1DreamWaQForwardEnvCfg):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_pace_terrain_play_settings(self, grid_size=3)
        _apply_pace_fitted_actuator(self)


@configclass
class GogoA1PaceDreamWaQMidRoughEnvCfg(GogoA1DreamWaQMidRoughEnvCfg):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_pace_fitted_actuator(self)


@configclass
class GogoA1PaceDreamWaQMidRoughEnvCfg_PLAY(GogoA1DreamWaQMidRoughEnvCfg):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_pace_terrain_play_settings(self, grid_size=4)
        _apply_pace_fitted_actuator(self)


@configclass
class GogoA1PaceDreamWaQRoughGeoEnvCfg(GogoA1DreamWaQRoughGeoEnvCfg):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_pace_fitted_actuator(self)


@configclass
class GogoA1PaceDreamWaQRoughGeoEnvCfg_PLAY(GogoA1DreamWaQRoughGeoEnvCfg):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_pace_terrain_play_settings(self, grid_size=5)
        _apply_pace_fitted_actuator(self)
