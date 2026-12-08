#!/usr/bin/env python3
"""Replay raw A1 MPC JSONL traces in Isaac Lab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--trace", type=Path, default=None, help="Single JSONL trace to replay.")
parser.add_argument(
    "--dataset",
    type=Path,
    default=REPO_ROOT / "data/amp/mpc_raw_long_20260908",
    help="Folder containing one or more JSONL traces.",
)
parser.add_argument("--spacing", type=float, default=1.4)
parser.add_argument("--speed", type=float, default=1.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

simulation_app = AppLauncher(args).app

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext
from isaaclab_assets.robots.unitree import UNITREE_A1_CFG

from gogo_learn.dreamwaq.mpc_trace import build_replay_states, load_mpc_trace


def _load_traces() -> list:
    if args.trace is not None:
        return [load_mpc_trace(args.trace)]
    dataset = args.dataset.resolve()
    traces = [load_mpc_trace(path) for path in sorted(dataset.glob("*.jsonl"))]
    if not traces:
        raise FileNotFoundError(f"no JSONL traces found in {dataset}")
    return traces


def _frame_dt(traces) -> float:
    dts = [trace.frame_dt for trace in traces if trace.frame_count > 1 and trace.frame_dt > 0.0]
    if not dts:
        return 0.002
    base = float(dts[0])
    for dt in dts[1:]:
        if abs(float(dt) - base) > 1.0e-6:
            raise ValueError(f"trace frame dt mismatch: {base} vs {dt}")
    return base


def main() -> int:
    traces = _load_traces()
    sim_dt = _frame_dt(traces)

    columns = min(5, max(1, len(traces)))
    origins = [
        torch.tensor(
            ((column - (columns - 1) * 0.5) * args.spacing, (0.5 - row) * args.spacing, 0.0),
            dtype=torch.float32,
            device=args.device,
        )
        for row, column in (divmod(index, columns) for index in range(len(traces)))
    ]
    states = [build_replay_states(trace, origin=tuple(float(value) for value in origin.tolist())) for trace, origin in zip(traces, origins)]

    sim = SimulationContext(sim_utils.SimulationCfg(dt=sim_dt, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/GroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8))
    )

    robots: list[Articulation] = []
    for index, trace in enumerate(traces):
        cfg = UNITREE_A1_CFG.replace(prim_path=f"/World/A1_{index}_{trace.metadata.get('name', trace.path.stem)}")
        cfg.spawn.articulation_props.fix_root_link = False
        robots.append(Articulation(cfg))

    sim.set_camera_view(eye=(6.8, 7.8, 5.4), target=(0.0, 0.0, 0.25))
    sim.reset()
    print("GOGO_MPC_TRACE_SIM_RESET_DONE", flush=True)

    joint_ids = []
    for robot, trace in zip(robots, traces):
        ids, names = robot.find_joints(list(trace.joint_order), preserve_order=True)
        if tuple(names) != trace.joint_order:
            raise RuntimeError(f"MPC joint order mismatch: {names}")
        joint_ids.append(torch.tensor(ids, dtype=torch.long, device=robot.device))
    print("GOGO_MPC_TRACE_ROBOTS_READY", flush=True)

    for robot, ids, trace, state in zip(robots, joint_ids, traces, states):
        print(f"GOGO_MPC_TRACE_INITIAL_LOOP_{trace.metadata.get('name', trace.path.stem)}", flush=True)
        frame_index = 0
        root_pose = torch.as_tensor(state.root_pose_w[frame_index], dtype=torch.float32, device=robot.device).unsqueeze(0)
        root_pose[:, 3:7] = root_pose[:, [6, 3, 4, 5]]
        root_com_velocity = torch.as_tensor(
            state.root_velocity_w[frame_index], dtype=torch.float32, device=robot.device
        ).unsqueeze(0)
        print(f"GOGO_MPC_TRACE_WRITE_ROOT_{trace.metadata.get('name', trace.path.stem)}", flush=True)
        robot.write_root_pose_to_sim(root_pose)
        print(f"GOGO_MPC_TRACE_WRITE_ROOT_DONE_{trace.metadata.get('name', trace.path.stem)}", flush=True)
        robot.write_root_com_velocity_to_sim(root_com_velocity)
        print(f"GOGO_MPC_TRACE_WRITE_VEL_DONE_{trace.metadata.get('name', trace.path.stem)}", flush=True)
        joint_ids = ids.tolist()
        positions = torch.as_tensor(trace.joint_pos[frame_index], dtype=torch.float32, device=robot.device).unsqueeze(0)
        velocities = torch.as_tensor(trace.joint_vel[frame_index], dtype=torch.float32, device=robot.device).unsqueeze(0)
        print(f"GOGO_MPC_TRACE_WRITE_JOINT_CALL_{trace.metadata.get('name', trace.path.stem)}", flush=True)
        robot.write_joint_state_to_sim(positions, velocities, joint_ids=joint_ids)
        print(f"GOGO_MPC_TRACE_WRITE_JOINT_DONE_{trace.metadata.get('name', trace.path.stem)}", flush=True)
        robot.reset()
        print(f"GOGO_MPC_TRACE_RESET_DONE_{trace.metadata.get('name', trace.path.stem)}", flush=True)
    print("GOGO_MPC_TRACE_INITIAL_STATE_WRITTEN", flush=True)

    frame = 0.0
    print("GOGO_MPC_TRACE_REPLAY_READY", flush=True)
    print({"dataset": str(args.dataset.resolve()), "traces": [str(trace.path) for trace in traces]}, flush=True)
    while simulation_app.is_running():
        print("GOGO_MPC_TRACE_LOOP_TICK", flush=True)
        for index, (robot, ids, trace, state) in enumerate(zip(robots, joint_ids, traces, states)):
            frame_index = int(frame) % trace.frame_count
            root_pose = torch.as_tensor(state.root_pose_w[frame_index], dtype=torch.float32, device=robot.device).unsqueeze(0)
            root_pose[:, 3:7] = root_pose[:, [6, 3, 4, 5]]
            root_com_velocity = torch.as_tensor(
                state.root_velocity_w[frame_index], dtype=torch.float32, device=robot.device
            ).unsqueeze(0)
            joint_ids = ids.tolist()
            positions = torch.as_tensor(trace.joint_pos[frame_index], dtype=torch.float32, device=robot.device).unsqueeze(0)
            velocities = torch.as_tensor(trace.joint_vel[frame_index], dtype=torch.float32, device=robot.device).unsqueeze(0)

            robot.write_root_pose_to_sim(root_pose)
            robot.write_root_com_velocity_to_sim(root_com_velocity)
            robot.write_joint_state_to_sim(positions, velocities, joint_ids=joint_ids)
            robot.write_data_to_sim()
            if index == 0 and frame_index % 200 == 0:
                print(
                    f"{trace.metadata.get('name', trace.path.stem)} frame={frame_index} "
                    f"t={trace.time_s[frame_index]:.3f}s",
                    flush=True,
                )

        sim.step()
        for robot in robots:
            robot.update(sim_dt)
        frame += max(float(args.speed), 0.01)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
