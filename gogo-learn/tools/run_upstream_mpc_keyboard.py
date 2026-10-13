"""Run the upstream A1 Convex MPC GUI with keyboard velocity commands."""
from __future__ import annotations

import sys
import time
import argparse

import numpy as np
import pybullet

from src.convex_mpc_controller import locomotion_controller
from src.convex_mpc_controller.locomotion_controller import ControllerMode, GaitType
from src.worlds import plane_world

TROT_MAX_X = 1.5
TROT_MAX_Y = 0.5
TROT_MAX_YAW = 1.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-x", type=float, default=1.5)
    parser.add_argument("--max-y", type=float, default=0.5)
    parser.add_argument("--max-yaw", type=float, default=1.0)
    args = parser.parse_args()
    if args.max_x <= 0.0 or args.max_y <= 0.0 or args.max_yaw <= 0.0:
        parser.error("--max-x, --max-y and --max-yaw must be positive")
    controller = locomotion_controller.LocomotionController(
        use_real_robot=False,
        show_gui=True,
        world_class=plane_world.PlaneWorld,
    )
    client = controller.pybullet_client
    speed = np.zeros(3, dtype=np.float64)
    last_report = 0.0
    controller.set_gait(GaitType.TROT)
    print("W/S: forward/backward, A/D: left/right, Q/E: rotate, Space: stop, Esc: exit", flush=True)
    try:
        while True:
            events = client.getKeyboardEvents()
            if 27 in events and events[27] & pybullet.KEY_WAS_TRIGGERED:
                break
            target = np.zeros(3, dtype=np.float64)
            if ord("w") in events and events[ord("w")] & pybullet.KEY_IS_DOWN:
                target[0] += args.max_x
            if ord("s") in events and events[ord("s")] & pybullet.KEY_IS_DOWN:
                target[0] -= args.max_x
            if ord("a") in events and events[ord("a")] & pybullet.KEY_IS_DOWN:
                target[1] += args.max_y
            if ord("d") in events and events[ord("d")] & pybullet.KEY_IS_DOWN:
                target[1] -= args.max_y
            if ord("q") in events and events[ord("q")] & pybullet.KEY_IS_DOWN:
                target[2] += args.max_yaw
            if ord("e") in events and events[ord("e")] & pybullet.KEY_IS_DOWN:
                target[2] -= args.max_yaw
            speed += np.clip(target - speed, -0.04, 0.04)
            speed = np.clip(speed, [-args.max_x, -args.max_y, -args.max_yaw], [args.max_x, args.max_y, args.max_yaw])
            # LocomotionController expects ratios relative to the selected gait's
            # physical limits, not relative to the user command cap.
            controller.set_desired_speed(
                (speed[0] / TROT_MAX_X, speed[1] / TROT_MAX_Y),
                speed[2] / TROT_MAX_YAW,
            )
            controller.set_controller_mode(ControllerMode.WALK if np.linalg.norm(speed) > 1.0e-3 else ControllerMode.STAND)
            now = time.monotonic()
            if now - last_report >= 1.0:
                print(
                    f"command target=({target[0]:+.3f},{target[1]:+.3f},{target[2]:+.3f}) "
                    f"ramped=({speed[0]:+.3f},{speed[1]:+.3f},{speed[2]:+.3f}) "
                    f"actual_v=({controller._state_estimator.com_velocity_body_frame[0]:+.3f},"
                    f"{controller._state_estimator.com_velocity_body_frame[1]:+.3f}) "
                    f"actual_wz={controller._robot.base_angular_velocity_body_frame[2]:+.3f} "
                    f"limits=({args.max_x:.3f},{args.max_y:.3f},{args.max_yaw:.3f})",
                    flush=True,
                )
                last_report = now
            if not controller.is_safe:
                controller.set_controller_mode(ControllerMode.DOWN)
                break
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("Keyboard interrupt received; stopping MPC safely.", flush=True)
    finally:
        controller.set_controller_mode(ControllerMode.TERMINATE)
        controller.run_thread.join(timeout=10.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
