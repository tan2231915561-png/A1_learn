#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

LOG_DIR="$(a1_log_dir sim_ik_motorcmd)"
rm -f "${LOG_DIR}"/*.log 2>/dev/null || true

export ROS_MASTER_URI=http://127.0.0.1:11311
export ROS_IP=127.0.0.1
export ROS_HOSTNAME=127.0.0.1
a1_source_ws

cleanup() {
    set +e
    if [[ -n "${LAUNCH_PID:-}" ]]; then kill "${LAUNCH_PID}" >/dev/null 2>&1 || true; fi
    pkill -TERM gzserver >/dev/null 2>&1 || true
    pkill -TERM gzclient >/dev/null 2>&1 || true
    pkill -TERM rosmaster >/dev/null 2>&1 || true
    pkill -TERM roslaunch >/dev/null 2>&1 || true
}
trap cleanup EXIT

a1_print_header "Start headless Gazebo A1"
cleanup
sleep 2
roslaunch unitree_guide gazeboSim.launch rname:="${A1_ROBOT_NAME}" wname:=earth gui:=false paused:=false \
    >"${LOG_DIR}/roslaunch.log" 2>&1 &
LAUNCH_PID=$!

python3 - <<'PY'
import subprocess
import time

deadline = time.time() + 45
last_out = ""
while time.time() < deadline:
    try:
        out = subprocess.check_output(["rostopic", "list"], stderr=subprocess.DEVNULL, text=True, timeout=3)
        last_out = out
        if "/a1_gazebo/FR_hip_controller/state" in out and "/a1_gazebo/RL_calf_controller/command" in out:
            raise SystemExit(0)
    except Exception:
        pass
    time.sleep(1)
print("ROS/Gazebo topics did not become ready. Last topic list:")
print(last_out)
raise SystemExit(1)
PY

a1_print_header "Verify FK/IK to MotorCmd in simulation"
rosrun unitree_guide a1_ik_fk_motorcmd_sim_probe \
    _robot_name:="${A1_ROBOT_NAME}" \
    _dz:=0.015 \
    _pre_stand_sec:=5.0 \
    _hold_sec:=4.0 \
    _max_joint_delta:=0.45 \
    _kp_scale:=0.7 \
    _kd_scale:=0.7 | tee "${LOG_DIR}/probe.log"

echo "logs: ${LOG_DIR}"

