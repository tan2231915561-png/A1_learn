#!/usr/bin/env python3
"""Parse A1 RL runtime LATENCY_METRIC lines into a compact training summary."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict


METRIC_RE = re.compile(r"^LATENCY_METRIC\s+(?P<body>.+)$")


def parse_metric_body(body: str) -> tuple[str, Dict[str, float]]:
    fields: Dict[str, float] = {}
    name = ""
    for token in body.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key == "name":
            name = value
            continue
        if key == "count":
            fields[key] = int(value)
            continue
        try:
            fields[key] = float(value)
        except ValueError:
            pass
    if not name:
        raise ValueError(f"LATENCY_METRIC without name: {body}")
    return name, fields


def parse_metrics(path: Path) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = METRIC_RE.match(line.strip())
        if not match:
            continue
        name, fields = parse_metric_body(match.group("body"))
        metrics[name] = fields
    return metrics


def metric(metrics: Dict[str, Dict[str, float]], name: str, field: str, fallback: float = 0.0) -> float:
    value = metrics.get(name, {}).get(field, fallback)
    return float(value)


def build_training_summary(metrics: Dict[str, Dict[str, float]]) -> Dict[str, object]:
    obs_host_mean = (
        metric(metrics, "receive_to_observation", "mean_ms")
        + metric(metrics, "observation_build", "mean_ms")
        + metric(metrics, "policy_compute", "mean_ms")
    )
    obs_host_p95 = (
        metric(metrics, "receive_to_observation", "p95_ms")
        + metric(metrics, "observation_build", "p95_ms")
        + metric(metrics, "policy_compute", "p95_ms")
    )
    action_host_mean = metric(metrics, "observation_to_send", "mean_ms")
    action_host_p95 = metric(metrics, "observation_to_send", "p95_ms")
    feedback_lower_bound_mean = metric(metrics, "cmd_send_to_next_lowstate_receive", "mean_ms")
    feedback_lower_bound_p95 = metric(metrics, "cmd_send_to_next_lowstate_receive", "p95_ms")

    return {
        "metrics": metrics,
        "training_delay_recommendation_ms": {
            "observation_host_pipeline_mean": obs_host_mean,
            "observation_host_pipeline_p95": obs_host_p95,
            "action_host_pipeline_mean": action_host_mean,
            "action_host_pipeline_p95": action_host_p95,
            "feedback_lower_bound_mean": feedback_lower_bound_mean,
            "feedback_lower_bound_p95": feedback_lower_bound_p95,
            "jitter_reference_p95": {
                "state_receive_residual": metric(metrics, "state_receive_residual", "p95_ms"),
                "loop_period": metric(metrics, "loop_period", "p95_ms"),
                "sleep_late": metric(metrics, "sleep_late", "p95_ms"),
                "policy_compute": metric(metrics, "policy_compute", "p95_ms"),
            },
        },
        "notes": [
            "host_pipeline values are directly measured on this PC",
            "state_receive_residual is tick-to-host arrival jitter, not absolute sensor age",
            "feedback_lower_bound is next LowState feedback timing, not confirmed motor execution completion",
        ],
    }


def print_table(metrics: Dict[str, Dict[str, float]]) -> None:
    columns = ["count", "mean_ms", "std_ms", "p95_ms", "p99_ms", "min_ms", "max_ms"]
    print("metric " + " ".join(f"{col:>12}" for col in columns))
    for name in sorted(metrics):
        row = metrics[name]
        values = []
        for col in columns:
            if col == "count":
                values.append(f"{int(row.get(col, 0)):12d}")
            else:
                values.append(f"{float(row.get(col, 0.0)):12.4f}")
        print(f"{name:34s} " + " ".join(values))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="Path to dryrun.log or execute.log")
    parser.add_argument("--json", action="store_true", help="Print JSON training summary")
    args = parser.parse_args()

    metrics = parse_metrics(args.log)
    if not metrics:
        raise SystemExit(f"No LATENCY_METRIC lines found in {args.log}")

    if args.json:
        print(json.dumps(build_training_summary(metrics), indent=2, sort_keys=True))
    else:
        print_table(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
