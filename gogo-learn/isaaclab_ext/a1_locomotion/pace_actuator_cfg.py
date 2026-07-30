"""Self-contained loader for the identified A1 PACE motor parameters."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import torch
from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions


A1_PACE_JOINT_ORDER: tuple[str, ...] = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
)

A1_PACE_DEFAULT_ROOT = Path("/home/cb/a1_motor_id_flow_20260726_clean")
A1_PACE_FIT_MANIFEST_SCHEMA = "a1_pace_fit_manifest/v1"
A1_PACE_FIT_TASK = "Isaac-Pace-A1-v0"
A1_PACE_KP = 25.0
A1_PACE_KD = 2.0
A1_PACE_EFFORT_LIMIT_NM = 33.5
A1_PACE_VELOCITY_LIMIT_RAD_S = 21.0
A1_PACE_FIT_DT_S = 0.002
A1_PACE_FIT_DECIMATION = 1
A1_PACE_FIT_FIX_ROOT_LINK = True
A1_PACE_FIT_FIXTURE_POSE = "upside_down_fixed_air"


class PaceBiasedDCMotor(DCMotor):
    """DC motor whose PD position error is computed in the encoder frame.

    PACE identifies a joint encoder bias q_b and applies it inside the PD law as
    kp * (q_des - q + q_b).  Since IsaacLab stores q as the physical joint
    position, this is equivalent to feeding q - q_b to the parent DCMotor.
    """

    cfg: "PaceBiasedDCMotorCfg"

    def __init__(self, cfg: "PaceBiasedDCMotorCfg", *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.encoder_bias = self._parse_joint_parameter(self.cfg.encoder_bias, 0.0)
        self._record_actuator_resolution(
            cfg_val=self.cfg.encoder_bias,
            new_val=self.encoder_bias[0],
            usd_val=0.0,
            joint_names=self.joint_names,
            joint_ids=self.joint_indices,
            actuator_param="encoder_bias",
        )

    def compute(
        self,
        control_action: ArticulationActions,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> ArticulationActions:
        encoder_joint_pos = joint_pos - self.encoder_bias
        return super().compute(control_action, encoder_joint_pos, joint_vel)


@configclass
class PaceBiasedDCMotorCfg(DCMotorCfg):
    """PACE DC motor with identified encoder bias applied in the PD controller."""

    class_type: type = PaceBiasedDCMotor
    encoder_bias: float | dict[str, float] = 0.0


@dataclass(frozen=True)
class A1PaceActuatorEvidence:
    parameters_path: Path
    parameters_sha256: str
    manifest_path: Path | None
    manifest_sha256: str
    mean_path: Path | None
    mean_sha256: str
    joint_order: tuple[str, ...]
    delay_steps_continuous: float
    delay_steps_rounded: int
    encoder_bias_max_abs_rad: float


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"PACE input must be a regular file: {path}")
    try:
        data = json.loads(
            path.read_text(encoding="ascii"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"non-finite JSON constant: {value}")),
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"cannot read strict JSON from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def _default_root() -> Path:
    return Path(os.environ.get("A1_MOTOR_ID_ROOT", str(A1_PACE_DEFAULT_ROOT))).expanduser()


def _default_parameters_path() -> Path:
    return Path(
        os.environ.get("A1_PACE_FIT_PARAMETERS", str(_default_root() / "results/fit/fit_parameters_readable.json"))
    ).expanduser()


def _default_manifest_path() -> Path:
    return Path(
        os.environ.get("A1_PACE_FIT_MANIFEST", str(_default_root() / "results/fit/a1_pace_fit_manifest.posthoc.json"))
    ).expanduser()


def _default_mean_path() -> Path:
    return Path(os.environ.get("A1_PACE_MEAN_PATH", str(_default_root() / "results/fit/mean_199.pt"))).expanduser()


def _validate_joint_order(value: Any, *, source: str) -> tuple[str, ...]:
    if tuple(value or ()) != A1_PACE_JOINT_ORDER:
        raise ValueError(f"{source} joint_order does not match the A1 PACE contract")
    return A1_PACE_JOINT_ORDER


def _number_mapping(data: Mapping[str, Any], key: str) -> dict[str, float]:
    value = data.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"PACE parameters require object field {key}")
    missing = [name for name in A1_PACE_JOINT_ORDER if name not in value]
    extra = [name for name in value.keys() if name not in A1_PACE_JOINT_ORDER]
    if missing or extra:
        raise ValueError(f"PACE parameter {key} joint keys mismatch: missing={missing}, extra={extra}")
    result: dict[str, float] = {}
    for joint_name in A1_PACE_JOINT_ORDER:
        raw = value[joint_name]
        if not _is_finite_real_number(raw):
            raise ValueError(f"PACE parameter {key}.{joint_name} must be a finite non-bool number")
        result[joint_name] = float(raw)
    return result


def _is_finite_real_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(float(value))


def _load_parameters(path: Path) -> dict[str, Any]:
    params = _load_json(path)
    _validate_joint_order(params.get("joint_order"), source=str(path))
    delay = params.get("delay_steps_continuous")
    if not _is_finite_real_number(delay):
        raise ValueError("PACE parameters require finite non-bool delay_steps_continuous")
    source_mean = params.get("source_mean")
    if not isinstance(source_mean, str) or not source_mean:
        raise ValueError("PACE parameters require non-empty string source_mean")
    return {
        "armature": _number_mapping(params, "armature"),
        "static_dynamic_friction": _number_mapping(params, "static_dynamic_friction"),
        "viscous_friction": _number_mapping(params, "viscous_friction"),
        "encoder_bias": _number_mapping(params, "encoder_bias"),
        "delay_steps_continuous": float(delay),
        "source_mean": source_mean,
    }


def _validate_manifest(path: Path, *, mean_path: Path | None) -> str:
    manifest = _load_json(path)
    if manifest.get("schema_version") != A1_PACE_FIT_MANIFEST_SCHEMA:
        raise ValueError(f"unsupported PACE fit manifest schema: {manifest.get('schema_version')!r}")
    if manifest.get("status") != "PASS":
        raise ValueError(f"PACE fit manifest status must be PASS, got {manifest.get('status')!r}")
    if manifest.get("task") != A1_PACE_FIT_TASK:
        raise ValueError(f"PACE fit manifest task must be {A1_PACE_FIT_TASK}")
    contract = manifest.get("environment_contract")
    if not isinstance(contract, Mapping):
        raise ValueError("PACE fit manifest is missing environment_contract")
    _validate_joint_order(contract.get("joint_order"), source=str(path))
    expected_contract = {
        "kp": A1_PACE_KP,
        "kd": A1_PACE_KD,
        "dt_s": A1_PACE_FIT_DT_S,
        "decimation": A1_PACE_FIT_DECIMATION,
        "fix_root_link": A1_PACE_FIT_FIX_ROOT_LINK,
        "fixture_pose": A1_PACE_FIT_FIXTURE_POSE,
    }
    for key, expected in expected_contract.items():
        observed = contract.get(key)
        if isinstance(expected, float):
            if not _is_finite_real_number(observed) or not math.isclose(float(observed), expected, rel_tol=0.0, abs_tol=1.0e-12):
                raise ValueError(f"PACE fit manifest contract {key} must be {expected}, got {observed!r}")
        elif observed != expected:
            raise ValueError(f"PACE fit manifest contract {key} must be {expected!r}, got {observed!r}")
    expected_mean_sha = manifest.get("mean_sha256")
    if not isinstance(expected_mean_sha, str) or len(expected_mean_sha) != 64:
        raise ValueError("PACE fit manifest mean_sha256 is invalid")
    if mean_path is not None and mean_path.is_file():
        observed = _sha256(mean_path)
        if observed != expected_mean_sha:
            raise ValueError(f"PACE mean SHA mismatch: {mean_path}")
    return expected_mean_sha


def load_fitted_a1_actuator(
    parameters_path: Path | None = None,
    *,
    fit_manifest_path: Path | None = None,
    mean_path: Path | None = None,
) -> tuple[DCMotorCfg, A1PaceActuatorEvidence]:
    """Load the identified A1 motor parameters into an IsaacLab DC motor cfg."""

    parameters_path = (parameters_path or _default_parameters_path()).resolve()
    fit_manifest_path = (fit_manifest_path or _default_manifest_path()).resolve()
    mean_path = (mean_path or _default_mean_path()).resolve()

    params = _load_parameters(parameters_path)
    manifest_sha = ""
    expected_mean_sha = ""
    if fit_manifest_path.is_file():
        expected_mean_sha = _validate_manifest(fit_manifest_path, mean_path=mean_path)
        manifest_sha = _sha256(fit_manifest_path)
    elif "A1_PACE_FIT_MANIFEST" in os.environ:
        raise ValueError(f"A1_PACE_FIT_MANIFEST does not exist: {fit_manifest_path}")
    else:
        fit_manifest_path = None

    mean_sha = ""
    if mean_path.is_file():
        if params["source_mean"] != mean_path.name:
            raise ValueError(f"PACE parameters source_mean {params['source_mean']!r} does not match {mean_path.name!r}")
        mean_sha = _sha256(mean_path)
        if expected_mean_sha and mean_sha != expected_mean_sha:
            raise ValueError(f"PACE mean SHA mismatch: {mean_path}")
    elif "A1_PACE_MEAN_PATH" in os.environ:
        raise ValueError(f"A1_PACE_MEAN_PATH does not exist: {mean_path}")
    else:
        mean_path = None

    static_dynamic = params["static_dynamic_friction"]
    actuator = PaceBiasedDCMotorCfg(
        joint_names_expr=list(A1_PACE_JOINT_ORDER),
        effort_limit=A1_PACE_EFFORT_LIMIT_NM,
        saturation_effort=A1_PACE_EFFORT_LIMIT_NM,
        velocity_limit=A1_PACE_VELOCITY_LIMIT_RAD_S,
        stiffness=A1_PACE_KP,
        damping=A1_PACE_KD,
        armature=params["armature"],
        friction=static_dynamic,
        dynamic_friction=static_dynamic,
        viscous_friction=params["viscous_friction"],
        encoder_bias=params["encoder_bias"],
    )
    delay = float(params["delay_steps_continuous"])
    encoder_bias = params["encoder_bias"]
    evidence = A1PaceActuatorEvidence(
        parameters_path=parameters_path,
        parameters_sha256=_sha256(parameters_path),
        manifest_path=fit_manifest_path,
        manifest_sha256=manifest_sha,
        mean_path=mean_path,
        mean_sha256=mean_sha,
        joint_order=A1_PACE_JOINT_ORDER,
        delay_steps_continuous=delay,
        delay_steps_rounded=int(round(delay)),
        encoder_bias_max_abs_rad=max(abs(value) for value in encoder_bias.values()),
    )
    return actuator, evidence
