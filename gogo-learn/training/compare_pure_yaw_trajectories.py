#!/usr/bin/env python3
"""Generate reproducible JSON and Markdown pure-yaw counterfactual reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.pure_yaw_counterfactual import (
    classify_comparison,
    interpret_classification,
    load_trajectory,
    score_trajectory,
    time_weighted_mean,
)


def _mean(values):
    return sum(values) / len(values)


def _trace_summary(path: Path) -> dict:
    trace = load_trajectory(path)
    score = score_trajectory(trace)
    times = [float(sample["t"]) for sample in trace.samples]
    return {
        "path": str(path.resolve()),
        "metadata": trace.metadata,
        "duration_s": score.duration_s,
        "mean_commanded_yaw": time_weighted_mean(times, [float(sample["command_b"][2]) for sample in trace.samples]),
        "mean_measured_yaw": time_weighted_mean(times, [float(sample["base_ang_vel_b"][2]) for sample in trace.samples]),
        "cross_controller_total_per_second": score.cross_controller_total_per_second,
        "cross_controller_window_total": score.cross_controller_window_total,
        "terms": {
            name: {
                "raw_mean": term.raw_mean,
                "weight": term.weight,
                "weighted_per_second": term.weighted_per_second,
                "window_total": term.window_total,
            }
            for name, term in score.terms.items()
        },
        "diagnostic_terms": score.diagnostic_terms,
    }


def _markdown(report: dict) -> str:
    lines = [
        "# A1 Pure-Yaw Offline Counterfactual",
        "",
        "MPC is the lifted-motion reference. The score is a controller-neutral proxy, not a replay of the complete training reward. DreamWaQ policy-only action costs are excluded.",
        "",
        "| direction | controller | commanded wz | measured wz | clearance | contact slide | airborne fraction | score/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for direction in ("left", "right"):
        for controller in ("mpc", "dreamwaq"):
            item = report["traces"][f"{controller}_{direction}"]
            terms = item["terms"]
            lines.append(
                f"| {direction} | {controller} | {item['mean_commanded_yaw']:.4f} | "
                f"{item['mean_measured_yaw']:.4f} | {terms['swing_clearance_proxy']['raw_mean']:.4f} | "
                f"{terms['contact_slide']['raw_mean']:.4f} | {item['diagnostic_terms']['airborne_fraction']:.4f} | "
                f"{item['cross_controller_total_per_second']:.4f} |"
            )
    lines.extend(["", "## Decisions", ""])
    for direction in ("left", "right", "combined"):
        decision = report["decisions"][direction]
        lines.append(
            f"- {direction}: `{decision['classification']}` "
            f"(MPC {decision['mpc_score_per_second']:.4f}, DreamWaQ {decision['dreamwaq_score_per_second']:.4f}, "
            f"relative gap {decision['relative_gap']:.1%})"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        report["interpretation"],
        "",
        "The total is a controller-neutral diagnostic score, not a claim that PyBullet MPC and Isaac/PACE have identical dynamics.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    for controller in ("mpc", "dreamwaq"):
        for direction in ("left", "right"):
            parser.add_argument(f"--{controller}-{direction}", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()

    traces = {
        key.replace("_", "-"): value
        for key, value in vars(args).items()
        if key.startswith(("mpc_", "dreamwaq_"))
    }
    summaries = {key.replace("-", "_"): _trace_summary(path) for key, path in traces.items()}
    expected_controller = {"mpc": "open_source_convex_mpc", "dreamwaq": "dreamwaq"}
    for key, summary in summaries.items():
        controller, direction = key.split("_")
        if summary["metadata"].get("controller") != expected_controller[controller]:
            raise ValueError(f"{key} controller metadata mismatch")
        command_sign = summary["mean_commanded_yaw"]
        if (direction == "left" and command_sign <= 0.0) or (direction == "right" and command_sign >= 0.0):
            raise ValueError(f"{key} command sign mismatch")
    decisions = {}
    for direction in ("left", "right"):
        mpc = summaries[f"mpc_{direction}"]["cross_controller_total_per_second"]
        dreamwaq = summaries[f"dreamwaq_{direction}"]["cross_controller_total_per_second"]
        decisions[direction] = {
            "mpc_score_per_second": mpc,
            "dreamwaq_score_per_second": dreamwaq,
            "relative_gap": (mpc - dreamwaq) / max(abs(mpc), abs(dreamwaq), 1.0e-9),
            "classification": classify_comparison(mpc, dreamwaq),
        }
    mpc_mean = _mean([decisions[direction]["mpc_score_per_second"] for direction in ("left", "right")])
    dreamwaq_mean = _mean([decisions[direction]["dreamwaq_score_per_second"] for direction in ("left", "right")])
    decisions["combined"] = {
        "mpc_score_per_second": mpc_mean,
        "dreamwaq_score_per_second": dreamwaq_mean,
        "relative_gap": (mpc_mean - dreamwaq_mean) / max(abs(mpc_mean), abs(dreamwaq_mean), 1.0e-9),
        "classification": classify_comparison(mpc_mean, dreamwaq_mean),
    }
    interpretation = interpret_classification(decisions["combined"]["classification"])
    interpretation += (
        " The physical telemetry independently shows whether left/right behavior is asymmetric. Establishing causality for the "
        "training reward requires replaying the exact phase-gated, touchdown-event, height, torque, power, and acceleration terms."
    )
    report = {"schema": "a1_pure_yaw_counterfactual_report/v1", "traces": summaries, "decisions": decisions, "interpretation": interpretation}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output_markdown.write_text(_markdown(report), encoding="utf-8")
    print(interpretation)


if __name__ == "__main__":
    main()
