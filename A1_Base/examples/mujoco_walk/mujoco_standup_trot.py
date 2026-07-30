#!/usr/bin/env python3
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

EXAMPLE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXAMPLE_DIR))

import mujoco_position_walk as walk  # noqa: E402


CROUCH_HEIGHT_M = 0.20
STAND_HEIGHT_M = 0.30
STANDUP_SEC = 3.0
SETTLE_SEC = 0.5
STEP_SEC = 0.25
TROT_DURATION_SEC = 5.0
STRIDE_M = 0.0
SWING_HEIGHT_M = 0.04
DIAGONAL_FR_RL = ("FR", "RL")
DIAGONAL_FL_RR = ("FL", "RR")


def smoothstep(s):
    s = max(0.0, min(1.0, float(s)))
    return s * s * (3.0 - 2.0 * s)


def cycloid_x(s, start_x, end_x):
    s = max(0.0, min(1.0, float(s)))
    return start_x + (end_x - start_x) * (s - math.sin(2.0 * math.pi * s) / (2.0 * math.pi))


def cycloid_z(s, ground_z, lift):
    s = max(0.0, min(1.0, float(s)))
    return ground_z + lift * math.sin(math.pi * s)


def nominal_feet(height_m=STAND_HEIGHT_M):
    return {
        leg: np.array([walk.FOOT_X[leg], walk.FOOT_Y[leg], -height_m], dtype=float)
        for leg in walk.LEG_ORDER
    }


def diagonal_offsets(swing_diagonal, at_end):
    if tuple(swing_diagonal) == DIAGONAL_FR_RL and not at_end:
        return {leg: 0.0 for leg in walk.LEG_ORDER}

    if tuple(swing_diagonal) == DIAGONAL_FR_RL:
        return {
            leg: (STRIDE_M if leg in DIAGONAL_FR_RL else -STRIDE_M)
            for leg in walk.LEG_ORDER
        }

    if tuple(swing_diagonal) == DIAGONAL_FL_RR and not at_end:
        return diagonal_offsets(DIAGONAL_FR_RL, at_end=True)

    if tuple(swing_diagonal) == DIAGONAL_FL_RR:
        return {
            leg: (STRIDE_M if leg in DIAGONAL_FL_RR else -STRIDE_M)
            for leg in walk.LEG_ORDER
        }

    raise ValueError(f"unsupported diagonal: {swing_diagonal}")


def standup_feet(ratio):
    height = CROUCH_HEIGHT_M + (STAND_HEIGHT_M - CROUCH_HEIGHT_M) * smoothstep(ratio)
    return nominal_feet(height)


def trot_step_feet(ratio, swing_diagonal):
    s = max(0.0, min(1.0, float(ratio)))
    swing_diagonal = tuple(swing_diagonal)
    stance_diagonal = tuple(leg for leg in walk.LEG_ORDER if leg not in swing_diagonal)
    feet = nominal_feet(STAND_HEIGHT_M)
    ground_z = -STAND_HEIGHT_M
    start_offsets = diagonal_offsets(swing_diagonal, at_end=False)
    end_offsets = diagonal_offsets(swing_diagonal, at_end=True)

    for leg in swing_diagonal:
        start_x = walk.FOOT_X[leg] + start_offsets[leg]
        end_x = walk.FOOT_X[leg] + end_offsets[leg]
        feet[leg] = np.array(
            [cycloid_x(s, start_x, end_x), walk.FOOT_Y[leg], cycloid_z(s, ground_z, SWING_HEIGHT_M)],
            dtype=float,
        )

    for leg in stance_diagonal:
        start_x = walk.FOOT_X[leg] + start_offsets[leg]
        end_x = walk.FOOT_X[leg] + end_offsets[leg]
        feet[leg] = np.array(
            [start_x + (end_x - start_x) * smoothstep(s), walk.FOOT_Y[leg], ground_z],
            dtype=float,
        )

    return feet


def feet_for_time(t):
    if t < STANDUP_SEC:
        return standup_feet(t / STANDUP_SEC)

    if t < STANDUP_SEC + SETTLE_SEC:
        return nominal_feet(STAND_HEIGHT_M)

    trot_t = t - STANDUP_SEC - SETTLE_SEC
    if trot_t >= TROT_DURATION_SEC:
        return nominal_feet(STAND_HEIGHT_M)

    phase_index = int(trot_t / STEP_SEC)
    phase_ratio = (trot_t - phase_index * STEP_SEC) / STEP_SEC
    if phase_index % 2 == 0:
        return trot_step_feet(phase_ratio, DIAGONAL_FR_RL)
    return trot_step_feet(phase_ratio, DIAGONAL_FL_RR)


def q_from_feet(feet):
    return walk.solve_robot_ik_body(feet)


def command_for_time(t, kp=95.0, kd=5.0):
    command = walk.make_position_command(q_from_feet(feet_for_time(t)), kp=kp, kd=kd)
    for leg_index in range(4):
        hip = leg_index * 3
        command.kp[hip] = 110.0
        command.kd[hip] = 7.0
    return command


def reset_to_crouch(adapter):
    feet = standup_feet(0.0)
    q = q_from_feet(feet)
    adapter.data.qpos[0:3] = np.array([0.0, 0.0, CROUCH_HEIGHT_M], dtype=float)
    adapter.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    adapter.data.qvel[:] = 0.0
    for index, q_i in zip(adapter.joint_qpos_addr, q):
        adapter.data.qpos[index] = q_i
    adapter.data.ctrl[:] = q
    walk.mujoco.mj_forward(adapter.model, adapter.data)


def run_trial(model_path, hold_sec=1.0):
    adapter = walk.MujocoA1Adapter(model_path)
    reset_to_crouch(adapter)
    dt = float(adapter.model.opt.timestep)
    start_x = adapter.base_x()
    total_sec = STANDUP_SEC + SETTLE_SEC + TROT_DURATION_SEC + hold_sec
    for _ in range(int(total_sec / dt)):
        sensor = adapter.read()
        if not sensor.ready_for_control:
            raise RuntimeError("sensor snapshot is not ready for control")
        adapter.write(command_for_time(sensor.timestamp_sec))
        adapter.step()
    return adapter.base_x() - start_x, float(adapter.data.qpos[2])


def run_viewer(model_path):
    try:
        import mujoco
        import mujoco.viewer
    except ImportError as exc:
        raise SystemExit(
            "MuJoCo viewer dependency is missing. Install with: "
            "bash scripts/15_setup_mujoco_venv.sh && "
            "source .venv-mujoco/bin/activate"
        ) from exc

    adapter = walk.MujocoA1Adapter(model_path)
    reset_to_crouch(adapter)
    dt = float(adapter.model.opt.timestep)

    print("A1_Base standup + in-place diagonal cycloid trot viewer starting...")
    print("Flow: stand up by IK interpolation, then fast FR+RL and FL+RR in-place swing steps.")
    print("Close the MuJoCo window to stop.")

    with mujoco.viewer.launch_passive(adapter.model, adapter.data) as viewer:
        viewer.cam.lookat[:] = [0.12, 0.0, 0.23]
        viewer.cam.distance = 1.65
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -18

        while True:
            step_start = time.time()
            sensor = adapter.read()
            adapter.write(command_for_time(sensor.timestamp_sec))
            adapter.step()
            viewer.sync()
            if not viewer.is_running():
                break
            sleep_time = dt - (time.time() - step_start)
            if sleep_time > 0.0:
                time.sleep(sleep_time)


def main():
    parser = argparse.ArgumentParser(description="A1_Base MuJoCo standup + in-place diagonal cycloid step demo.")
    parser.add_argument("--model", default=str(EXAMPLE_DIR / "a1_minimal.xml"))
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--max-abs-distance", type=float, default=0.08)
    args = parser.parse_args()

    model_path = Path(args.model)
    if args.viewer:
        run_viewer(model_path)
        return

    distance, height = run_trial(model_path)
    print(
        f"MUJOCO_STANDUP_TROT_RESULT x_drift_m {distance:.5f} "
        f"base_height_m {height:.5f}"
    )
    if abs(distance) > args.max_abs_distance:
        raise SystemExit(
            f"FAIL in-place trot drifted {distance:.5f} m, "
            f"expected abs drift <= {args.max_abs_distance:.5f} m"
        )
    if height < 0.18:
        raise SystemExit(f"FAIL standup trot base height {height:.5f} m is too low")
    print("PASS standup interpolation and fast in-place diagonal cycloid steps completed")


if __name__ == "__main__":
    main()
