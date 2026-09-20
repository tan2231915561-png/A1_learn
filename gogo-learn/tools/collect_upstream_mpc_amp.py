"""Collect omnidirectional A1 expert motions from the open-source Convex MPC controller."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from src.convex_mpc_controller import locomotion_controller
from src.convex_mpc_controller.locomotion_controller import ControllerMode, GaitType


SOURCE_LEG_ORDER = ("FR", "FL", "RR", "RL")
TARGET_LEG_ORDER = ("FL", "FR", "RL", "RR")
TARGET_JOINT_ORDER = tuple(
    f"{leg}_{joint}_joint"
    for leg in TARGET_LEG_ORDER
    for joint in ("hip", "thigh", "calf")
)


def reorder_leg_blocks(values) -> list:
    values = np.asarray(values)
    if values.shape[0] != 12:
        raise ValueError(f"expected 12 joint values, got {values.shape}")
    blocks = {leg: values[index * 3 : (index + 1) * 3] for index, leg in enumerate(SOURCE_LEG_ORDER)}
    return np.concatenate([blocks[leg] for leg in TARGET_LEG_ORDER]).tolist()


def reorder_legs(values) -> list:
    values = list(values)
    if len(values) != 4:
        raise ValueError(f"expected four leg values, got {len(values)}")
    source = dict(zip(SOURCE_LEG_ORDER, values))
    return [source[leg] for leg in TARGET_LEG_ORDER]


class AMPExpertController(locomotion_controller.LocomotionController):
    def __init__(self, command: tuple[float, float, float]):
        self.command = np.asarray(command, dtype=np.float64)
        self.telemetry: list[dict] = []
        super().__init__(use_real_robot=False, show_gui=False)

    def _update_logging(self, action, qp_sol):
        del action, qp_sol
        robot = self._robot
        foot_body = reorder_legs(robot.foot_positions_in_base_frame.tolist())
        self.telemetry.append(
            {
                "t": float(self._time_since_reset),
                "command_b": self.command.tolist(),
                "base_lin_vel_b": np.asarray(self._state_estimator.com_velocity_body_frame).tolist(),
                "base_ang_vel_b": np.asarray(robot.base_angular_velocity_body_frame).tolist(),
                "base_pos_w": np.asarray(robot.base_position).tolist(),
                "base_quat_xyzw": np.asarray(robot.base_orientation_quat).tolist(),
                "base_height": float(robot.base_position[2]),
                "joint_pos": reorder_leg_blocks(robot.motor_angles),
                "joint_vel": reorder_leg_blocks(robot.motor_velocities),
                "foot_pos_body": foot_body,
                "foot_contact": [bool(value) for value in reorder_legs(robot.foot_contacts)],
                "safe": bool(self.is_safe),
            }
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--vx", type=float, default=0.0)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--warmup", type=float, default=3.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    command = (args.vx, args.vy, args.yaw)
    controller = AMPExpertController(command)
    try:
        controller.set_gait(GaitType.TROT)
        # The controller API accepts ratios of gait-specific maxima.
        controller.set_desired_speed([args.vx / 1.5, args.vy / 0.5], args.yaw / 1.0)
        controller.set_controller_mode(ControllerMode.WALK)
        deadline = time.monotonic() + 60.0
        while controller.time_since_reset < args.duration + args.warmup and controller.is_safe:
            if time.monotonic() > deadline:
                raise TimeoutError("MPC collection exceeded 60 seconds wall time")
            time.sleep(0.005)
    finally:
        controller.set_controller_mode(ControllerMode.TERMINATE)
        controller.run_thread.join(timeout=10.0)

    samples = [sample for sample in controller.telemetry if sample["t"] >= args.warmup]
    if len(samples) < 100:
        raise RuntimeError(f"MPC produced only {len(samples)} steady-state samples")
    if not all(sample["safe"] for sample in samples):
        raise RuntimeError("MPC became unsafe during the steady-state window")
    t0 = samples[0]["t"]
    for sample in samples:
        sample["t"] -= t0

    source_root = Path.cwd()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source_root, text=True).strip()
    metadata = {
        "schema": "gogo_a1_mpc_amp_expert/v1",
        "name": args.name,
        "controller": "open_source_convex_mpc",
        "source": "yxyang/fast_and_efficient",
        "source_commit": commit,
        "joint_order": list(TARGET_JOINT_ORDER),
        "foot_order": list(TARGET_LEG_ORDER),
        "frame": "body_x_forward_y_left_z_up",
        "command_b": list(command),
        "warmup_s": args.warmup,
        "duration_s": args.duration,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps({"metadata": metadata}) + "\n")
        for sample in samples:
            stream.write(json.dumps(sample) + "\n")
    print(json.dumps({"output": str(args.output), "samples": len(samples), "last_t": samples[-1]["t"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
