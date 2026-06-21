#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

LOG_DIR="$(a1_log_dir real_height_sine_damping_execute)"
a1_source_ws
a1_require_executable "${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_height_sine_damping_real_probe"

a1_print_header "Execute guarded A1 height sine damping plan"
echo "This sends MIT low-level position commands to all 12 A1 motors."
echo "Expected motion: 3s to 35cm, 5s sine 35cm-20cm, 2s to 15cm, then damping."
echo "Keep the robot supported and keep the remote emergency stop ready."
echo "Run 09_real_height_sine_damping_dryrun.sh first."
echo "Set A1_CONFIRM_HEIGHT_SINE=YES to execute."

if [[ "${A1_CONFIRM_HEIGHT_SINE:-}" != "YES" ]]; then
    echo "Refusing to run. Example:"
    echo "  A1_CONFIRM_HEIGHT_SINE=YES ${BASH_SOURCE[0]}"
    exit 2
fi

"${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_height_sine_damping_real_probe" \
    --execute \
    --max-step-dq "${A1_HEIGHT_MAX_STEP_DQ:-0.0035}" \
    --min-abs-det "${A1_HEIGHT_MIN_ABS_DET:-0.003}" \
    --joint-limit-tol "${A1_JOINT_LIMIT_TOL:-0.06}" \
    --kp-scale "${A1_KP_SCALE:-0.45}" \
    --kd-scale "${A1_KD_SCALE:-0.75}" | tee "${LOG_DIR}/execute.log"

echo "logs: ${LOG_DIR}"
