#!/usr/bin/env python3
"""在固定地形和控制条件下，可复现地对比多个 DreamWaQ checkpoint。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASK = "Gogo-A1-PACE-DreamWaQ-PaperRewards-MixedTerrain-InitLevel3-Play-v0"
DEFAULT_LEVELS = (0, 3, 5, 7, 9)
EVALUATION_SCHEMA = "dreamwaq_locomotion_evaluation/v2"
CONTRACT_SCHEMA = "dreamwaq_capability_result_contract/v2"
REPORT_SCHEMA = "dreamwaq_capability_benchmark/v2"
COMPARISON_EPSILON = 1.0e-9
MIN_FORWARD_GAIN_M = 0.10
MAX_FORWARD_REGRESSION_M = 0.10


@dataclass(frozen=True)
class CheckpointSpec:
    label: str
    path: Path


@dataclass(frozen=True)
class BenchmarkSettings:
    task: str = DEFAULT_TASK
    num_envs: int = 100
    steps: int = 600
    seed: int = 42
    command_x: float = 0.35
    command_y: float = 0.0
    command_yaw: float = 0.0
    terrain_cols: int = 20
    max_level: int = 9
    terrain_types: str | None = None
    nominal_dynamics: bool = True


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_tree_sha256(paths: list[Path]) -> str:
    """Hash evaluation-relevant Python sources without depending on absolute paths."""
    digest = hashlib.sha256()
    found = False
    for root_index, raw_path in enumerate(paths):
        path = raw_path.resolve()
        if path.is_file():
            files = [path]
            root = path.parent
        elif path.is_dir():
            files = sorted(
                candidate
                for candidate in path.rglob("*.py")
                if "__pycache__" not in candidate.parts
            )
            root = path
        else:
            continue
        for candidate in files:
            found = True
            relative = candidate.relative_to(root).as_posix()
            digest.update(f"{root_index}:{relative}\0".encode("utf-8"))
            digest.update(candidate.read_bytes())
            digest.update(b"\0")
    if not found:
        raise ValueError("no evaluation source files found for fingerprinting")
    return digest.hexdigest()


def build_result_contract(
    *,
    checkpoint: Path,
    checkpoint_sha256: str,
    evaluator: Path,
    source_sha256: str,
    level: int,
    settings: BenchmarkSettings,
    runtime_identity: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": CONTRACT_SCHEMA,
        "checkpoint": {
            "path": str(checkpoint.resolve()),
            "sha256": checkpoint_sha256,
        },
        "evaluator": str(evaluator.resolve()),
        "source_sha256": source_sha256,
        "level": int(level),
        "difficulty": float(level) / float(settings.max_level),
        "settings": asdict(settings),
        "runtime": runtime_identity,
    }


def validate_result_contract(expected: dict[str, Any], observed: dict[str, Any]) -> None:
    if observed != expected:
        raise ValueError(
            "reusable result contract does not match this benchmark invocation; "
            "use a new output directory or rerun without --reuse-results"
        )


def parse_checkpoint_spec(value: str) -> CheckpointSpec:
    if "=" not in value:
        raise ValueError("checkpoint must use LABEL=PATH")
    label, raw_path = value.split("=", 1)
    label = label.strip()
    raw_path = raw_path.strip()
    if not label or not raw_path or re.fullmatch(r"[A-Za-z0-9_.-]+", label) is None:
        raise ValueError("checkpoint must use LABEL=PATH with a filesystem-safe label")
    return CheckpointSpec(label=label, path=Path(raw_path))


def parse_levels(value: str) -> tuple[int, ...]:
    try:
        levels = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError("levels must be comma-separated integers") from exc
    if not levels or len(set(levels)) != len(levels) or any(level < 0 for level in levels):
        raise ValueError("levels must be unique non-negative integers")
    return levels


def build_evaluator_command(
    *,
    python_executable: Path,
    evaluator: Path,
    checkpoint: Path,
    level: int,
    summary_json: Path,
    settings: BenchmarkSettings,
) -> list[str]:
    if settings.max_level <= 0 or level < 0 or level > settings.max_level:
        raise ValueError(f"level must be within 0..{settings.max_level}, got {level}")
    difficulty = level / settings.max_level
    command = [
        str(python_executable),
        str(evaluator),
        "--task",
        settings.task,
        "--checkpoint",
        str(checkpoint),
        "--num_envs",
        str(settings.num_envs),
        "--steps",
        str(settings.steps),
        "--seed",
        str(settings.seed),
        "--command_x",
        str(settings.command_x),
        "--command_y",
        str(settings.command_y),
        "--command_yaw",
        str(settings.command_yaw),
        "--terrain_rows",
        "1",
        "--terrain_cols",
        str(settings.terrain_cols),
        "--terrain_difficulty_min",
        f"{difficulty:.6f}",
        "--terrain_difficulty_max",
        f"{difficulty:.6f}",
        "--summary-json",
        str(summary_json),
        "--headless",
    ]
    if settings.terrain_types:
        command.extend(("--terrain_types", settings.terrain_types))
    if settings.nominal_dynamics:
        command.append("--nominal_dynamics")
    return command


def _optional_float(summary: dict[str, Any], key: str) -> float | None:
    value = summary.get(key)
    return None if value is None else float(value)


def result_row(label: str, checkpoint: Path, level: int, max_level: int, summary: dict[str, Any]) -> dict[str, Any]:
    num_envs = int(summary["num_envs"])
    if num_envs <= 0:
        raise ValueError("evaluation summary num_envs must be positive")
    command_x = float(summary["command_x_mean"])
    base_vx = float(summary["base_vx_mean"])
    front_load = _optional_float(summary, "front_load_fraction_mean")
    rear_load = _optional_float(summary, "rear_load_fraction_mean")
    load_imbalance = None
    if front_load is not None and rear_load is not None:
        load_imbalance = abs(front_load - rear_load) * 0.5
    com_p95 = summary.get("com_to_support_center_body_xy_abs_p95_m")
    lateral_signed = float(summary["integrated_lateral_body_mean"])
    lateral_abs = float(summary["integrated_lateral_body_abs_mean"])
    return {
        "model": label,
        "checkpoint": str(checkpoint.resolve()),
        "level": int(level),
        "difficulty": float(level) / float(max_level),
        "num_envs": num_envs,
        "steps": int(summary.get("steps", 0)),
        "seconds": _optional_float(summary, "seconds"),
        "first_episode_duration_mean_s": _optional_float(summary, "first_episode_duration_mean_s"),
        "first_episode_sample_fraction": _optional_float(summary, "first_episode_sample_fraction"),
        "envs_with_done": int(summary["envs_with_done"]),
        "termination_fraction": float(summary["envs_with_done"]) / num_envs,
        "command_x_mean": command_x,
        "base_vx_mean": base_vx,
        "tracking_error_x_abs": abs(command_x - base_vx),
        "forward_distance_m": float(summary["integrated_forward_body_mean"]),
        "lateral_drift_signed_m": lateral_signed,
        "lateral_drift_abs_mean_m": lateral_abs,
        "reward_mean": float(summary["reward_mean"]),
        "valid_support_fraction": _optional_float(summary, "valid_support_fraction"),
        "front_load_fraction": front_load,
        "rear_load_fraction": rear_load,
        "load_imbalance_abs": load_imbalance,
        "com_support_x_abs_p95_m": None if com_p95 is None else float(com_p95[0]),
        "com_support_y_abs_p95_m": None if com_p95 is None else float(com_p95[1]),
        "base_roll_abs_mean_rad": _optional_float(summary, "base_roll_abs_mean_rad"),
        "base_roll_abs_p95_rad": _optional_float(summary, "base_roll_abs_p95_rad"),
        "base_pitch_abs_mean_rad": _optional_float(summary, "base_pitch_abs_mean_rad"),
        "base_pitch_abs_p95_rad": _optional_float(summary, "base_pitch_abs_p95_rad"),
        "front_stance_width_mean_m": _optional_float(summary, "front_stance_width_mean_m"),
        "rear_stance_width_mean_m": _optional_float(summary, "rear_stance_width_mean_m"),
        "centerline_crossing_fraction": _optional_float(summary, "foot_centerline_crossing_fraction"),
        "cenet_velocity_mse_mean": _optional_float(summary, "cenet_velocity_mse_mean"),
        "nonfinite_reward_count": int(summary["nonfinite_reward_count"]),
        "reward_valid_fraction": float(summary["reward_valid_fraction"]),
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    if not rows or any(row.get(key) is None for row in rows):
        raise ValueError(f"benchmark rows must all contain {key}")
    values = [float(row[key]) for row in rows]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"benchmark rows contain non-finite values for {key}")
    return sum(values) / len(values)


def compare_candidate(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    *,
    hard_levels: tuple[int, ...],
) -> dict[str, Any]:
    baseline_by_level = {int(row["level"]): row for row in baseline_rows}
    candidate_by_level = {int(row["level"]): row for row in candidate_rows}
    if set(baseline_by_level) != set(candidate_by_level):
        raise ValueError("baseline and candidate levels must match")
    if any(level not in baseline_by_level for level in hard_levels):
        raise ValueError("hard levels must be included in benchmark levels")

    baseline_hard = [baseline_by_level[level] for level in hard_levels]
    candidate_hard = [candidate_by_level[level] for level in hard_levels]
    baseline_hard_done = _mean(baseline_hard, "termination_fraction")
    candidate_hard_done = _mean(candidate_hard, "termination_fraction")
    baseline_hard_forward = _mean(baseline_hard, "forward_distance_m")
    candidate_hard_forward = _mean(candidate_hard, "forward_distance_m")
    hard_done_delta_pp = 100.0 * (candidate_hard_done - baseline_hard_done)
    hard_forward_relative = (candidate_hard_forward - baseline_hard_forward) / max(
        abs(baseline_hard_forward), 1.0e-9
    )
    hard_forward_delta = candidate_hard_forward - baseline_hard_forward
    tracking_delta = _mean(candidate_rows, "tracking_error_x_abs") - _mean(
        baseline_rows, "tracking_error_x_abs"
    )
    lateral_delta = _mean(candidate_rows, "lateral_drift_abs_mean_m") - _mean(
        baseline_rows, "lateral_drift_abs_mean_m"
    )
    load_delta = _mean(candidate_hard, "load_imbalance_abs") - _mean(
        baseline_hard, "load_imbalance_abs"
    )
    roll_delta = _mean(candidate_hard, "base_roll_abs_p95_rad") - _mean(
        baseline_hard, "base_roll_abs_p95_rad"
    )
    pitch_delta = _mean(candidate_hard, "base_pitch_abs_p95_rad") - _mean(
        baseline_hard, "base_pitch_abs_p95_rad"
    )
    crossing_delta = _mean(candidate_hard, "centerline_crossing_fraction") - _mean(
        baseline_hard, "centerline_crossing_fraction"
    )
    all_rows = baseline_rows + candidate_rows
    nonfinite_count = sum(int(row["nonfinite_reward_count"]) for row in all_rows)
    reward_valid = min(float(row["reward_valid_fraction"]) for row in all_rows)

    forward_capability_gain = (
        hard_forward_delta >= MIN_FORWARD_GAIN_M - COMPARISON_EPSILON
        and hard_forward_relative >= 0.05 - COMPARISON_EPSILON
        and candidate_hard_forward > 0.0
    )
    capability_gain = hard_done_delta_pp <= -2.0 + COMPARISON_EPSILON or forward_capability_gain
    hard_forward_preserved = not (
        hard_forward_delta < -MAX_FORWARD_REGRESSION_M - COMPARISON_EPSILON
        and hard_forward_relative < -0.05 - COMPARISON_EPSILON
    )
    guardrails = {
        "nonfinite": nonfinite_count == 0,
        "hard_termination": hard_done_delta_pp <= 2.0 + COMPARISON_EPSILON,
        "hard_forward": hard_forward_preserved,
        "tracking": tracking_delta <= 0.02 + COMPARISON_EPSILON,
        "lateral_drift": lateral_delta <= 0.10 + COMPARISON_EPSILON,
        "load_balance": load_delta <= 0.03 + COMPARISON_EPSILON,
        "roll": roll_delta <= 0.03 + COMPARISON_EPSILON,
        "pitch": pitch_delta <= 0.03 + COMPARISON_EPSILON,
        "centerline_crossing": crossing_delta <= 0.01 + COMPARISON_EPSILON,
    }
    if not guardrails["nonfinite"]:
        classification = "invalid"
    elif capability_gain and all(guardrails.values()):
        classification = "improved"
    elif capability_gain:
        classification = "tradeoff"
    elif not all(guardrails.values()):
        classification = "regressed"
    else:
        classification = "not_proven"

    return {
        "candidate": candidate_rows[0]["model"],
        "classification": classification,
        "hard_levels": list(hard_levels),
        "hard_termination_baseline": baseline_hard_done,
        "hard_termination_candidate": candidate_hard_done,
        "hard_termination_delta_pp": hard_done_delta_pp,
        "hard_forward_baseline_m": baseline_hard_forward,
        "hard_forward_candidate_m": candidate_hard_forward,
        "hard_forward_delta_m": hard_forward_delta,
        "hard_forward_relative_change": hard_forward_relative,
        "tracking_error_delta": tracking_delta,
        "lateral_drift_delta_m": lateral_delta,
        "hard_load_imbalance_delta": load_delta,
        "hard_roll_p95_delta_rad": roll_delta,
        "hard_pitch_p95_delta_rad": pitch_delta,
        "hard_centerline_crossing_delta": crossing_delta,
        "nonfinite_reward_count": nonfinite_count,
        "minimum_reward_valid_fraction": reward_valid,
        "capability_gain": capability_gain,
        "guardrails": guardrails,
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def _fmt_percent(value: Any, digits: int = 1) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}%}"


def render_markdown(report: dict[str, Any]) -> str:
    settings = report["settings"]
    hard_levels = settings.get("hard_levels", settings["levels"][-2:])
    labels = {
        "improved": "能力提升",
        "tradeoff": "存在权衡",
        "regressed": "能力退化",
        "not_proven": "未证明提升",
        "invalid": "结果无效",
    }
    guardrail_labels = {
        "nonfinite": "数值有限性",
        "hard_termination": "困难地形终止率",
        "hard_forward": "困难地形前进距离",
        "tracking": "速度追踪",
        "lateral_drift": "绝对横漂",
        "load_balance": "前后载荷平衡",
        "roll": "横滚姿态",
        "pitch": "俯仰姿态",
        "centerline_crossing": "足端越中线",
    }
    lines = [
        "# DreamWaQ 能力基准报告",
        "",
        "## 可复现条件",
        "",
        f"- 基线模型：`{report['baseline']}`",
        f"- 随机种子：`{settings['seed']}`",
        f"- 环境数量：`{settings['num_envs']}`",
        f"- 每组步数：`{settings['steps']}`",
        f"- 固定等级：`{settings['levels']}`",
        f"- 困难等级：`{hard_levels}`",
        f"- 命令：`vx={settings['command_x']}, vy={settings['command_y']}, wz={settings['command_yaw']}`",
        f"- 动力学：`{'标称' if settings['nominal_dynamics'] else '随机化'}`",
        "- 统计口径：每个环境仅统计首次终止前的样本；速度误差为 `abs(平均命令 vx - 平均实际 vx)`。",
        "",
        "## 门控结论",
        "",
        "| 候选模型 | 结论 | 未通过保护条件 | 困难地形终止率变化 | 困难地形前进距离变化 | 速度误差变化 | 绝对横漂变化 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for comparison in report["comparisons"]:
        failed_guardrails = "、".join(
            guardrail_labels.get(name, name)
            for name, passed in comparison["guardrails"].items()
            if not passed
        ) or "无"
        lines.append(
            f"| {comparison['candidate']} | {labels[comparison['classification']]} | {failed_guardrails} | "
            f"{comparison['hard_termination_delta_pp']:+.2f} pp | "
            f"{comparison['hard_forward_relative_change']:+.1%} | "
            f"{comparison['tracking_error_delta']:+.3f} m/s | "
            f"{comparison['lateral_drift_delta_m']:+.3f} m |"
        )
    lines.extend(
        [
            "",
            "## 原始指标",
            "",
            "| 模型 | 等级 | 终止率 | 首次生存时长 | 实际 vx | x 跟踪误差 | 前进距离 | 绝对横漂 | roll P95 | pitch P95 | 后腿载荷 | 越中线率 | CENet MSE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["rows"]:
        rear_load = row.get("rear_load_fraction")
        lines.append(
            f"| {row['model']} | {row['level']} | {row['termination_fraction']:.1%} | "
            f"{_fmt(row.get('first_episode_duration_mean_s'), 2)} s | "
            f"{row['base_vx_mean']:.3f} | {row['tracking_error_x_abs']:.3f} | "
            f"{row['forward_distance_m']:.3f} | {row['lateral_drift_abs_mean_m']:.3f} | "
            f"{_fmt(row.get('base_roll_abs_p95_rad'))} | {_fmt(row.get('base_pitch_abs_p95_rad'))} | "
            f"{_fmt_percent(rear_load)} | "
            f"{_fmt_percent(row.get('centerline_crossing_fraction'), 2)} | "
            f"{_fmt(row.get('cenet_velocity_mse_mean'), 6)} |"
        )
    lines.extend(
        [
            "",
            "## 判定规则",
            "",
            "困难地形能力提升要求终止率至少降低 2 个百分点，或平均前进距离同时增加至少 5% 和 0.10 m。困难地形前进距离只有在同时下降超过 5% 和 0.10 m 时才视为破坏保护条件。此外要求：困难地形终止率恶化不超过 2 个百分点、全等级速度误差恶化不超过 0.02 m/s、绝对横漂恶化不超过 0.10 m，并通过数值、载荷、姿态和足端越中线保护条件。所有阈值使用统一浮点容差。单个 seed 的结果用于工程筛选，不等同于统计显著性结论。",
            "",
        ]
    )
    return "\n".join(lines)


def _detect_isaaclab_path() -> Path | None:
    configured = os.environ.get("ISAACLAB_PATH")
    if configured:
        return Path(configured)
    spec = importlib.util.find_spec("isaaclab")
    if spec is None or spec.origin is None:
        return None
    for parent in Path(spec.origin).resolve().parents:
        if (parent / "scripts" / "reinforcement_learning" / "rsl_rl").is_dir():
            return parent
    return None


def _benchmark_environment(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    isaaclab_path = args.isaaclab_path or _detect_isaaclab_path()
    if isaaclab_path is not None:
        env["ISAACLAB_PATH"] = str(Path(isaaclab_path).resolve())
    pace_root = args.pace_repository_root or (
        Path(env["A1_PACE_REPOSITORY_ROOT"]) if env.get("A1_PACE_REPOSITORY_ROOT") else None
    )
    if pace_root is not None:
        pace_root = Path(pace_root).resolve()
        env["A1_PACE_REPOSITORY_ROOT"] = str(pace_root)
        python_paths = [pace_root / "source" / "pace_sim2real"]
        bundled_runtime = pace_root.parent.parent / "runtime" / "rsl_rl_3_0_1"
        if bundled_runtime.is_dir():
            python_paths.insert(0, bundled_runtime)
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(str(path) for path in python_paths if path.exists())
        if existing:
            env["PYTHONPATH"] += os.pathsep + existing
    if args.pace_fit_manifest is not None:
        env["A1_PACE_FIT_MANIFEST"] = str(args.pace_fit_manifest.resolve())
    if args.pace_mean is not None:
        env["PACE_MEAN"] = str(args.pace_mean.resolve())
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env.setdefault("GOGO_A1_LATENCY_MODEL", "0")
    env.setdefault("GOGO_SKIP_EXPORT", "1")
    return env


def _resolve_executable(executable: Path) -> Path:
    located = shutil.which(str(executable))
    resolved = Path(located).resolve() if located else executable.resolve()
    if not resolved.is_file():
        raise ValueError(f"Python executable does not exist: {executable}")
    return resolved


def _runtime_identity(python_executable: Path, env: dict[str, str]) -> dict[str, Any]:
    resolved_python = _resolve_executable(python_executable)
    identity: dict[str, Any] = {
        "python": {
            "path": str(resolved_python),
            "sha256": file_sha256(resolved_python),
        },
        "isaaclab_path": env.get("ISAACLAB_PATH"),
        "pace_repository_root": env.get("A1_PACE_REPOSITORY_ROOT"),
        "latency_model": env.get("GOGO_A1_LATENCY_MODEL"),
    }
    for key in ("A1_PACE_FIT_MANIFEST", "PACE_MEAN"):
        raw_path = env.get(key)
        path = Path(raw_path).resolve() if raw_path else None
        identity[key.lower()] = (
            {"path": str(path), "sha256": file_sha256(path)}
            if path is not None and path.is_file()
            else None
        )
    return identity


def _evaluation_source_paths(evaluator: Path, env: dict[str, str]) -> list[Path]:
    paths = [
        evaluator,
        REPO_ROOT / "gogo_learn" / "dreamwaq",
        REPO_ROOT / "isaaclab_ext" / "a1_locomotion",
        REPO_ROOT / "training" / "isaaclab_train.py",
    ]
    isaaclab_path_value = env.get("ISAACLAB_PATH")
    if isaaclab_path_value:
        isaaclab_path = Path(isaaclab_path_value).resolve()
        paths.extend(
            (
                isaaclab_path / "source" / "isaaclab" / "isaaclab",
                isaaclab_path / "source" / "isaaclab_assets" / "isaaclab_assets",
                isaaclab_path / "source" / "isaaclab_rl" / "isaaclab_rl",
                isaaclab_path / "source" / "isaaclab_tasks" / "isaaclab_tasks",
                isaaclab_path / "scripts" / "reinforcement_learning" / "rsl_rl" / "cli_args.py",
            )
        )
    pace_root_value = env.get("A1_PACE_REPOSITORY_ROOT")
    if pace_root_value:
        pace_root = Path(pace_root_value).resolve()
        paths.append(pace_root / "source" / "pace_sim2real" / "pace_sim2real")
        paths.append(pace_root.parent.parent / "runtime" / "rsl_rl_3_0_1" / "rsl_rl")
    return paths


def _same_path(left: str | Path, right: str | Path) -> bool:
    return os.path.normcase(str(Path(left).resolve())) == os.path.normcase(str(Path(right).resolve()))


def validate_evaluation_summary(
    summary: dict[str, Any],
    *,
    checkpoint: Path,
    level: int,
    settings: BenchmarkSettings,
) -> None:
    expected_scalars = {
        "schema": EVALUATION_SCHEMA,
        "sample_scope": "first_episode_until_termination",
        "task": settings.task,
        "num_envs": settings.num_envs,
        "steps": settings.steps,
        "seed": settings.seed,
        "terrain_rows": 1,
        "terrain_cols": settings.terrain_cols,
        "nominal_dynamics": settings.nominal_dynamics,
    }
    for key, expected in expected_scalars.items():
        if summary.get(key) != expected:
            raise ValueError(f"evaluation summary {key} mismatch: expected {expected!r}, got {summary.get(key)!r}")
    if not _same_path(summary.get("checkpoint", ""), checkpoint):
        raise ValueError("evaluation summary checkpoint path does not match the requested checkpoint")

    expected_difficulty = float(level) / float(settings.max_level)
    difficulty_range = summary.get("terrain_difficulty_range")
    if not isinstance(difficulty_range, list | tuple) or len(difficulty_range) != 2:
        raise ValueError("evaluation summary has no valid terrain_difficulty_range")
    if any(abs(float(value) - expected_difficulty) > 1.1e-6 for value in difficulty_range):
        raise ValueError("evaluation summary terrain difficulty does not match the requested level")

    expected_commands = {
        "command_x_mean": settings.command_x,
        "command_y_mean": settings.command_y,
        "command_yaw_mean": settings.command_yaw,
    }
    for key, expected in expected_commands.items():
        value = summary.get(key)
        if value is None or not math.isfinite(float(value)) or abs(float(value) - expected) > 1.0e-6:
            raise ValueError(f"evaluation summary {key} does not match the fixed command")

    if settings.terrain_types:
        expected_terrains = [name.strip() for name in settings.terrain_types.split(",") if name.strip()]
        if summary.get("terrain_types") != expected_terrains:
            raise ValueError("evaluation summary terrain types do not match the requested terrain ablation")

    required_finite = (
        "base_vx_mean",
        "integrated_forward_body_mean",
        "integrated_lateral_body_mean",
        "integrated_lateral_body_abs_mean",
        "reward_mean",
        "reward_valid_fraction",
        "first_episode_sample_fraction",
        "valid_support_fraction",
        "front_load_fraction_mean",
        "rear_load_fraction_mean",
        "base_roll_abs_mean_rad",
        "base_roll_abs_p95_rad",
        "base_pitch_abs_mean_rad",
        "base_pitch_abs_p95_rad",
        "front_stance_width_mean_m",
        "rear_stance_width_mean_m",
        "foot_centerline_crossing_fraction",
        "cenet_velocity_mse_mean",
    )
    missing_or_nonfinite = [
        key
        for key in required_finite
        if summary.get(key) is None or not math.isfinite(float(summary[key]))
    ]
    if missing_or_nonfinite:
        raise ValueError(f"evaluation summary is missing finite required metrics: {missing_or_nonfinite}")
    if not 0 <= int(summary.get("envs_with_done", -1)) <= settings.num_envs:
        raise ValueError("evaluation summary envs_with_done is outside the valid range")
    if int(summary.get("nonfinite_reward_count", -1)) < 0:
        raise ValueError("evaluation summary nonfinite_reward_count is invalid")
    for key in ("reward_valid_fraction", "first_episode_sample_fraction", "valid_support_fraction"):
        if not 0.0 <= float(summary[key]) <= 1.0:
            raise ValueError(f"evaluation summary {key} is outside 0..1")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(
    *,
    checkpoints: tuple[CheckpointSpec, ...],
    levels: tuple[int, ...],
    hard_levels: tuple[int, ...],
    settings: BenchmarkSettings,
    output_dir: Path,
    python_executable: Path,
    evaluator: Path,
    env: dict[str, str],
    reuse_results: bool,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_identity = _runtime_identity(python_executable, env)
    source_sha256 = source_tree_sha256(_evaluation_source_paths(evaluator, env))
    checkpoint_sha256 = {
        checkpoint.label: file_sha256(checkpoint.path.resolve())
        for checkpoint in checkpoints
    }
    rows: list[dict[str, Any]] = []
    total = len(checkpoints) * len(levels)
    index = 0
    for checkpoint in checkpoints:
        for level in levels:
            index += 1
            result_dir = output_dir / "raw" / checkpoint.label / f"level_{level}"
            result_dir.mkdir(parents=True, exist_ok=True)
            summary_path = result_dir / "summary.json"
            contract_path = result_dir / "contract.json"
            log_path = result_dir / "console.log"
            expected_contract = build_result_contract(
                checkpoint=checkpoint.path,
                checkpoint_sha256=checkpoint_sha256[checkpoint.label],
                evaluator=evaluator,
                source_sha256=source_sha256,
                level=level,
                settings=settings,
                runtime_identity=runtime_identity,
            )
            command = build_evaluator_command(
                python_executable=python_executable,
                evaluator=evaluator,
                checkpoint=checkpoint.path.resolve(),
                level=level,
                summary_json=summary_path,
                settings=settings,
            )
            print(f"[{index}/{total}] {checkpoint.label} level={level}", flush=True)
            reused = reuse_results and summary_path.is_file()
            if reused:
                if not contract_path.is_file():
                    raise ValueError(
                        f"cannot reuse {summary_path}: matching contract.json is missing; "
                        "rerun into a new output directory"
                    )
                observed_contract = json.loads(contract_path.read_text(encoding="utf-8"))
                validate_result_contract(expected_contract, observed_contract)
            else:
                completed = subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    env=env,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    check=False,
                )
                log_path.write_text(
                    completed.stdout + ("\n[stderr]\n" + completed.stderr if completed.stderr else ""),
                    encoding="utf-8",
                )
                if completed.returncode != 0:
                    tail = "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-40:])
                    raise RuntimeError(
                        f"evaluation failed for {checkpoint.label} level {level} "
                        f"with exit code {completed.returncode}:\n{tail}"
                    )
            if not summary_path.is_file():
                raise RuntimeError(f"evaluation did not write summary: {summary_path}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            validate_evaluation_summary(
                summary,
                checkpoint=checkpoint.path,
                level=level,
                settings=settings,
            )
            if not reused:
                contract_path.write_text(
                    json.dumps(expected_contract, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            rows.append(result_row(checkpoint.label, checkpoint.path, level, settings.max_level, summary))

    baseline_label = checkpoints[0].label
    baseline_rows = [row for row in rows if row["model"] == baseline_label]
    comparisons = [
        compare_candidate(
            baseline_rows,
            [row for row in rows if row["model"] == checkpoint.label],
            hard_levels=hard_levels,
        )
        for checkpoint in checkpoints[1:]
    ]
    report = {
        "schema": REPORT_SCHEMA,
        "created_at": datetime.now().astimezone().isoformat(),
        "baseline": baseline_label,
        "checkpoints": [asdict(checkpoint) | {"path": str(checkpoint.path.resolve())} for checkpoint in checkpoints],
        "settings": asdict(settings)
        | {
            "levels": list(levels),
            "hard_levels": list(hard_levels),
        },
        "source_sha256": source_sha256,
        "runtime": runtime_identity,
        "rows": rows,
        "comparisons": comparisons,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    _write_csv(output_dir / "results.csv", rows)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True, help="Repeat LABEL=PATH; first is baseline.")
    parser.add_argument("--levels", default=",".join(map(str, DEFAULT_LEVELS)))
    parser.add_argument("--hard-levels", default=None, help="Defaults to the two highest requested levels.")
    parser.add_argument("--max-level", type=int, default=9)
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--num-envs", type=int, default=100)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--command-x", type=float, default=0.35)
    parser.add_argument("--command-y", type=float, default=0.0)
    parser.add_argument("--command-yaw", type=float, default=0.0)
    parser.add_argument("--terrain-cols", type=int, default=20)
    parser.add_argument("--terrain-types", default=None)
    parser.add_argument("--randomized-dynamics", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--python", dest="python_executable", type=Path, default=Path(sys.executable))
    parser.add_argument("--evaluator", type=Path, default=REPO_ROOT / "training" / "evaluate_dreamwaq_locomotion.py")
    parser.add_argument("--isaaclab-path", type=Path, default=None)
    parser.add_argument("--pace-repository-root", type=Path, default=None)
    parser.add_argument("--pace-fit-manifest", type=Path, default=None)
    parser.add_argument("--pace-mean", type=Path, default=None)
    parser.add_argument("--reuse-results", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        checkpoints = tuple(parse_checkpoint_spec(value) for value in args.checkpoint)
        levels = parse_levels(args.levels)
        hard_levels = parse_levels(args.hard_levels) if args.hard_levels else levels[-2:]
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if len(checkpoints) < 2:
        raise SystemExit("at least two --checkpoint LABEL=PATH values are required")
    positive_arguments = {
        "--max-level": args.max_level,
        "--num-envs": args.num_envs,
        "--steps": args.steps,
        "--terrain-cols": args.terrain_cols,
    }
    invalid_positive = [name for name, value in positive_arguments.items() if value <= 0]
    if invalid_positive:
        raise SystemExit(f"arguments must be positive: {invalid_positive}")
    command_values = (args.command_x, args.command_y, args.command_yaw)
    if not all(math.isfinite(value) for value in command_values):
        raise SystemExit("command values must be finite")
    labels = [checkpoint.label for checkpoint in checkpoints]
    if len(set(labels)) != len(labels):
        raise SystemExit("checkpoint labels must be unique")
    missing = [str(checkpoint.path) for checkpoint in checkpoints if not checkpoint.path.is_file()]
    if missing:
        raise SystemExit(f"checkpoint files do not exist: {missing}")
    if any(level > args.max_level for level in levels):
        raise SystemExit(f"levels must be within 0..{args.max_level}")
    if any(level not in levels for level in hard_levels):
        raise SystemExit("hard levels must be included in levels")

    settings = BenchmarkSettings(
        task=args.task,
        num_envs=args.num_envs,
        steps=args.steps,
        seed=args.seed,
        command_x=args.command_x,
        command_y=args.command_y,
        command_yaw=args.command_yaw,
        terrain_cols=args.terrain_cols,
        max_level=args.max_level,
        terrain_types=args.terrain_types,
        nominal_dynamics=not args.randomized_dynamics,
    )
    output_dir = args.output_dir or (
        REPO_ROOT.parent
        / "outputs"
        / "capability_benchmarks"
        / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    if args.dry_run:
        for checkpoint in checkpoints:
            for level in levels:
                command = build_evaluator_command(
                    python_executable=args.python_executable,
                    evaluator=args.evaluator,
                    checkpoint=checkpoint.path,
                    level=level,
                    summary_json=output_dir / "raw" / checkpoint.label / f"level_{level}" / "summary.json",
                    settings=settings,
                )
                print(subprocess.list2cmdline(command))
        return 0

    report = run_benchmark(
        checkpoints=checkpoints,
        levels=levels,
        hard_levels=hard_levels,
        settings=settings,
        output_dir=output_dir,
        python_executable=args.python_executable,
        evaluator=args.evaluator,
        env=_benchmark_environment(args),
        reuse_results=args.reuse_results,
    )
    for comparison in report["comparisons"]:
        print(f"{comparison['candidate']}: {comparison['classification']}")
    print(f"report: {(output_dir / 'report.md').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
