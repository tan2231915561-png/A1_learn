#!/usr/bin/env python3
import sys
import time
from pathlib import Path

try:
    import mujoco
    import mujoco.viewer
except ImportError as exc:
    raise SystemExit(
        "MuJoCo viewer dependency is missing. Install with: "
        "bash scripts/15_setup_mujoco_venv.sh && "
        "source .venv-mujoco/bin/activate"
    ) from exc

EXAMPLE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXAMPLE_DIR))

import mujoco_position_walk as walk  # noqa: E402


def main():
    adapter = walk.MujocoA1Adapter(EXAMPLE_DIR / "a1_minimal.xml")
    dt = float(adapter.model.opt.timestep)
    stand_cmd = walk.make_position_command(walk.NORMAL_STAND_Q, kp=85.0, kd=2.5)

    print("A1_Base MuJoCo viewer starting...")
    print("Close the MuJoCo window to stop.")

    with mujoco.viewer.launch_passive(adapter.model, adapter.data) as viewer:
        viewer.cam.lookat[:] = [0.08, 0.0, 0.22]
        viewer.cam.distance = 1.55
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -18

        while True:
            step_start = time.time()
            sim_t = float(adapter.data.time)
            if sim_t < 1.0:
                cmd = stand_cmd
            else:
                q_des = walk.gait_targets(sim_t - 1.0)
                cmd = walk.make_position_command(q_des, kp=72.0, kd=2.0)

            adapter.write(cmd)
            adapter.step()
            viewer.sync()
            if not viewer.is_running():
                break

            sleep_time = dt - (time.time() - step_start)
            if sleep_time > 0.0:
                time.sleep(sleep_time)


if __name__ == "__main__":
    main()
