"""Controller-neutral scoring for A1 pure-yaw trajectories."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCHEMA = "a1_pure_yaw_trajectory/v1"
CANONICAL_FEET = ("FL", "FR", "RL", "RR")
UPSTREAM_FEET = ("FR", "FL", "RR", "RL")
CANONICAL_JOINTS = tuple(
    f"{leg}_{joint}_joint" for leg in CANONICAL_FEET for joint in ("hip", "thigh", "calf")
)
CANONICAL_FRAME = {"world": "x-forward,y-left,z-up", "body": "x-forward,y-left,z-up"}
VECTOR_FIELDS = {
    "command_b": 3,
    "base_lin_vel_b": 3,
    "base_ang_vel_b": 3,
    "base_rpy": 3,
    "foot_pos_w": 4,
    "foot_vel_w": 4,
    "foot_contact": 4,
    "joint_pos": 12,
    "joint_vel": 12,
    "joint_torque": 12,
}


@dataclass(frozen=True)
class Trajectory:
    metadata: dict[str, Any]
    samples: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class TermScore:
    raw_mean: float
    weight: float
    weighted_per_second: float
    window_total: float


@dataclass(frozen=True)
class ScoreReport:
    duration_s: float
    terms: dict[str, TermScore]
    diagnostic_terms: dict[str, float]
    cross_controller_total_per_second: float
    cross_controller_window_total: float


def canonicalize_upstream_a1(feet: list[Any], joints: list[Any]) -> tuple[list[Any], list[Any]]:
    """Map yxyang/fast_and_efficient's FR,FL,RR,RL leg-major arrays to canonical order."""
    if len(feet) != 4 or len(joints) != 12:
        raise ValueError("upstream A1 arrays must contain 4 feet and 12 joints")
    leg_index = {name: index for index, name in enumerate(UPSTREAM_FEET)}
    mapped_feet = [feet[leg_index[name]] for name in CANONICAL_FEET]
    mapped_joints = [
        joints[leg_index[name] * 3 + joint_offset]
        for name in CANONICAL_FEET
        for joint_offset in range(3)
    ]
    return mapped_feet, mapped_joints


def classify_comparison(lifted_score: float, dragging_score: float, margin: float = 0.10) -> str:
    """Classify score separation while treating differences below ``margin`` as inconclusive."""
    scale = max(abs(lifted_score), abs(dragging_score), 1.0e-9)
    relative_difference = (lifted_score - dragging_score) / scale
    if relative_difference > margin:
        return "objective_favors_lifted_motion"
    if relative_difference < -margin:
        return "objective_favors_dragging_motion"
    return "insufficient_reward_margin"


def interpret_classification(classification: str) -> str:
    interpretations = {
        "objective_favors_lifted_motion": (
            "The controller-neutral proxy favors lifted motion, but it does not reproduce the complete training reward; "
            "optimization, exploration, and reward design remain competing explanations."
        ),
        "objective_favors_dragging_motion": (
            "The controller-neutral proxy favors the dragging trajectory. This diagnoses the proxy, not the complete "
            "training reward, which still requires exact in-environment term replay."
        ),
        "insufficient_reward_margin": (
            "The controller-neutral proxy is below the decision margin. This is descriptive evidence of weak separation "
            "under the proxy, not proof that the complete training reward caused the learned behavior."
        ),
    }
    try:
        return interpretations[classification]
    except KeyError as exc:
        raise ValueError(f"unknown classification: {classification}") from exc


def time_weighted_mean(times: list[float], values: list[float]) -> float:
    if len(times) != len(values) or len(times) < 2:
        raise ValueError("times and values must have the same length of at least two")
    duration = times[-1] - times[0]
    if duration <= 0.0:
        raise ValueError("times must be strictly increasing")
    integral = 0.0
    for left_t, right_t, left_value, right_value in zip(times, times[1:], values, values[1:]):
        dt = right_t - left_t
        if dt <= 0.0:
            raise ValueError("times must be strictly increasing")
        integral += dt * (left_value + right_value) * 0.5
    return integral / duration


def _all_finite(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, list):
        return all(_all_finite(item) for item in value)
    return False


def _validate_sample(sample: dict[str, Any], index: int) -> None:
    required = {"t", "base_height", *VECTOR_FIELDS}
    missing = required.difference(sample)
    if missing:
        raise ValueError(f"sample {index} missing fields: {sorted(missing)}")
    if not _all_finite([sample["t"], sample["base_height"]]):
        raise ValueError(f"sample {index} scalar values must be finite")
    for field, length in VECTOR_FIELDS.items():
        value = sample[field]
        if not isinstance(value, list) or len(value) != length:
            raise ValueError(f"sample {index} field {field} must have length {length}")
        if field in {"foot_pos_w", "foot_vel_w"} and any(not isinstance(row, list) or len(row) != 3 for row in value):
            raise ValueError(f"sample {index} field {field} must have shape [4, 3]")
        if not _all_finite(value):
            raise ValueError(f"sample {index} field {field} values must be finite")
    if any(type(contact) is not bool for contact in sample["foot_contact"]):
        raise ValueError(f"sample {index} field foot_contact values must be booleans")
    if "policy_action" in sample:
        if not isinstance(sample["policy_action"], list) or len(sample["policy_action"]) != 12:
            raise ValueError(f"sample {index} field policy_action must have length 12")
        if not _all_finite(sample["policy_action"]):
            raise ValueError(f"sample {index} field policy_action values must be finite")


def load_trajectory(path: str | Path) -> Trajectory:
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records or set(records[0]) != {"metadata"}:
        raise ValueError("first JSONL record must contain only metadata")
    metadata = records[0]["metadata"]
    if metadata.get("schema") != SCHEMA:
        raise ValueError(f"unsupported schema: {metadata.get('schema')!r}")
    if metadata.get("feet_order") != list(CANONICAL_FEET):
        raise ValueError(f"feet_order must be {list(CANONICAL_FEET)}")
    if metadata.get("joint_order") != list(CANONICAL_JOINTS):
        raise ValueError(f"joint_order must be {list(CANONICAL_JOINTS)}")
    if metadata.get("frame") != CANONICAL_FRAME:
        raise ValueError(f"frame must be {CANONICAL_FRAME}")
    samples = tuple(records[1:])
    if len(samples) < 2:
        raise ValueError("trajectory must contain at least two samples")
    previous_t = -math.inf
    for index, sample in enumerate(samples):
        _validate_sample(sample, index)
        current_t = float(sample["t"])
        if current_t <= previous_t:
            raise ValueError("sample time must be strictly increasing")
        previous_t = current_t
    return Trajectory(metadata=metadata, samples=samples)


def score_trajectory(trajectory: Trajectory) -> ScoreReport:
    samples = trajectory.samples
    times = [float(sample["t"]) for sample in samples]
    duration = float(samples[-1]["t"]) - float(samples[0]["t"])
    if duration <= 0.0:
        raise ValueError("trajectory duration must be positive")

    yaw_tracking = []
    planar_tracking = []
    upright = []
    vertical_motion = []
    swing_clearance = []
    contact_slide = []
    stepping_activity = []
    for sample in samples:
        yaw_error = float(sample["command_b"][2]) - float(sample["base_ang_vel_b"][2])
        planar_error_sq = sum(
            (float(sample["command_b"][axis]) - float(sample["base_lin_vel_b"][axis])) ** 2 for axis in (0, 1)
        )
        yaw_tracking.append(math.exp(-(yaw_error**2) / (0.30**2)))
        planar_tracking.append(math.exp(-planar_error_sq / (0.50**2)))
        upright.append(float(sample["base_rpy"][0]) ** 2 + float(sample["base_rpy"][1]) ** 2)
        vertical_motion.append(float(sample["base_lin_vel_b"][2]) ** 2)

        clearances = [max(0.0, float(position[2]) - 0.012) for position in sample["foot_pos_w"]]
        airborne = [not bool(contact) for contact in sample["foot_contact"]]
        swing_clearance.append(sum(min(clearance / 0.035, 1.0) for clearance, air in zip(clearances, airborne) if air) / 4.0)
        contact_slide.append(
            sum(math.hypot(float(velocity[0]), float(velocity[1])) for velocity, contact in zip(sample["foot_vel_w"], sample["foot_contact"]) if contact)
            / 4.0
        )
        stepping_activity.append(sum(airborne) / 4.0)

    definitions = {
        "yaw_tracking": (time_weighted_mean(times, yaw_tracking), 0.50),
        "planar_tracking": (time_weighted_mean(times, planar_tracking), 1.00),
        "upright_error": (time_weighted_mean(times, upright), -0.20),
        "vertical_velocity": (time_weighted_mean(times, vertical_motion), -2.00),
        "swing_clearance_proxy": (time_weighted_mean(times, swing_clearance), 0.25),
        "contact_slide": (time_weighted_mean(times, contact_slide), -0.05),
    }
    terms = {
        name: TermScore(raw, weight, raw * weight, raw * weight * duration)
        for name, (raw, weight) in definitions.items()
    }

    diagnostics: dict[str, float] = {"airborne_fraction": time_weighted_mean(times, stepping_activity)}
    if all("policy_action" in sample for sample in samples):
        rates = []
        for previous, current in zip(samples, samples[1:]):
            dt = float(current["t"]) - float(previous["t"])
            squared_rate = sum(
                ((float(right) - float(left)) / dt) ** 2
                for left, right in zip(previous["policy_action"], current["policy_action"])
            ) / 12.0
            rates.append(squared_rate)
        rate_times = [(times[index] + times[index + 1]) * 0.5 for index in range(len(times) - 1)]
        if len(rates) == 1:
            diagnostics["policy_action_rate"] = rates[0]
        else:
            diagnostics["policy_action_rate"] = time_weighted_mean(rate_times, rates)

    total_per_second = sum(term.weighted_per_second for term in terms.values())
    return ScoreReport(
        duration_s=duration,
        terms=terms,
        diagnostic_terms=diagnostics,
        cross_controller_total_per_second=total_per_second,
        cross_controller_window_total=total_per_second * duration,
    )
