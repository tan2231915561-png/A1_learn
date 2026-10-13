"""Collect pure-yaw telemetry from yxyang/fast_and_efficient in its native PyBullet runtime."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from analysis.pure_yaw_counterfactual import CANONICAL_FEET, SCHEMA, canonicalize_upstream_a1
from src.convex_mpc_controller import locomotion_controller
from src.convex_mpc_controller.locomotion_controller import ControllerMode, GaitType


CANONICAL_JOINTS = tuple(
    f"{leg}_{joint}_joint"
    for leg in CANONICAL_FEET
    for joint in ("hip", "thigh", "calf")
)


class TelemetryController(locomotion_controller.LocomotionController):
    def __init__(self, commanded_yaw: float):
        self.commanded_yaw = commanded_yaw
        self.telemetry = []
        super().__init__(use_real_robot=False, show_gui=False)

    def _update_logging(self, action, qp_sol):
        del action, qp_sol
        robot = self._robot
        foot_states = [
            robot.pybullet_client.getLinkState(robot.quadruped, link_id, computeLinkVelocity=1)
            for link_id in robot._foot_link_ids
        ]
        foot_pos, _ = canonicalize_upstream_a1(
            [list(state[0]) for state in foot_states],
            [value for state in foot_states for value in state[6]][:12],
        )
        # The helper's joint mapping is reused for each flattened 4x3 physical array.
        _, foot_vel_flat = canonicalize_upstream_a1([None] * 4, [value for state in foot_states for value in state[6]])
        foot_vel = [foot_vel_flat[index:index + 3] for index in range(0, 12, 3)]
        contacts, joint_pos = canonicalize_upstream_a1(list(robot.foot_contacts), list(robot.motor_angles))
        _, joint_vel = canonicalize_upstream_a1([None] * 4, list(robot.motor_velocities))
        _, joint_torque = canonicalize_upstream_a1([None] * 4, list(robot.motor_torques))
        self.telemetry.append({
            "t": float(self._time_since_reset),
            "command_b": [0.0, 0.0, self.commanded_yaw],
            "base_lin_vel_b": np.asarray(self._state_estimator.com_velocity_body_frame).tolist(),
            "base_ang_vel_b": np.asarray(robot.base_angular_velocity_body_frame).tolist(),
            "base_rpy": list(robot.base_orientation_rpy),
            "base_height": float(robot.base_position[2]),
            "foot_pos_w": foot_pos,
            "foot_vel_w": foot_vel,
            "foot_contact": [bool(value) for value in contacts],
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "joint_torque": joint_torque,
        })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaw", type=float, required=True, choices=(-0.4, 0.4))
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--warmup", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    controller = TelemetryController(args.yaw)
    try:
        controller.set_gait(GaitType.TROT)
        controller.set_desired_speed([0.0, 0.0], args.yaw)
        controller.set_controller_mode(ControllerMode.WALK)
        while controller.time_since_reset < args.duration + args.warmup and controller.is_safe:
            time.sleep(0.01)
    finally:
        controller.set_controller_mode(ControllerMode.TERMINATE)
        controller.run_thread.join(timeout=10.0)

    samples = [sample for sample in controller.telemetry if sample["t"] >= args.warmup]
    if len(samples) < 2:
        raise RuntimeError("MPC produced fewer than two steady-state samples")
    t0 = samples[0]["t"]
    for sample in samples:
        sample["t"] -= t0

    upstream_root = Path.cwd()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream_root, text=True).strip()
    metadata = {
        "schema": SCHEMA,
        "controller": "open_source_convex_mpc",
        "source": "yxyang/fast_and_efficient",
        "source_commit": commit,
        "feet_order": list(CANONICAL_FEET),
        "joint_order": list(CANONICAL_JOINTS),
        "frame": {"world": "x-forward,y-left,z-up", "body": "x-forward,y-left,z-up"},
        "commanded_yaw": args.yaw,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps({"metadata": metadata}) + "\n")
        for sample in samples:
            stream.write(json.dumps(sample) + "\n")
    print(f"wrote {len(samples)} samples to {args.output}")


if __name__ == "__main__":
    main()
