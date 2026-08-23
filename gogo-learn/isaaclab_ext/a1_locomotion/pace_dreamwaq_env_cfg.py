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
    GogoA1DreamWaQForwardEnvCfg_PLAY,
    GogoA1DreamWaQMidRoughEnvCfg,
    GogoA1DreamWaQMidRoughEnvCfg_PLAY,
    GogoA1DreamWaQRoughGeoEnvCfg,
    GogoA1DreamWaQRoughGeoEnvCfg_PLAY,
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
    actuator, evidence = load_fitted_a1_actuator(
        _required_environment_path("A1_PACE_FIT_MANIFEST"),
        pace_repository_root=_required_environment_path("A1_PACE_REPOSITORY_ROOT"),
    )
    cfg.scene.robot.actuators = {"base_legs": actuator}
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
class GogoA1PaceDreamWaQFlatStartEnvCfg_PLAY(GogoA1DreamWaQFlatStartEnvCfg_PLAY):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_pace_fitted_actuator(self)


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
class GogoA1PaceDreamWaQForwardEnvCfg_PLAY(GogoA1DreamWaQForwardEnvCfg_PLAY):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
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
class GogoA1PaceDreamWaQMidRoughEnvCfg_PLAY(GogoA1DreamWaQMidRoughEnvCfg_PLAY):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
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
class GogoA1PaceDreamWaQRoughGeoEnvCfg_PLAY(GogoA1DreamWaQRoughGeoEnvCfg_PLAY):
    pace_fit_manifest_path: str = ""
    pace_fit_manifest_sha256: str = ""
    pace_mean_path: str = ""
    pace_mean_sha256: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_pace_fitted_actuator(self)
