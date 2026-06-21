#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

LOG_DIR="$(a1_log_dir real_standup_trot_execute)"
a1_source_ws
a1_require_executable "${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_standup_trot_real_probe"

a1_print_header "Execute A1 standup + 5s in-place diagonal trot through MIT MotorCmd"
echo "This sends low-level position commands to all 12 A1 motors."
echo "Expected motion: 3s standup to 30cm, 0.5s settle, 5s high-frequency in-place diagonal trot, then damping."
echo "Keep the robot supported and keep the remote emergency stop ready."
echo "Run 19_real_standup_trot_dryrun.sh first."
echo "Set A1_CONFIRM_STANDUP_TROT=YES to execute."

if [[ "${A1_CONFIRM_STANDUP_TROT:-}" != "YES" ]]; then
    echo "Refusing to run. Example:"
    echo "  A1_CONFIRM_STANDUP_TROT=YES ${BASH_SOURCE[0]}"
    exit 2
fi

"${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_standup_trot_real_probe" \
    --execute \
    --max-step-dq "${A1_TROT_MAX_STEP_DQ:-0.018}" \
    --min-abs-det "${A1_TROT_MIN_ABS_DET:-0.001}" \
    --joint-limit-tol "${A1_JOINT_LIMIT_TOL:-0.06}" \
    --kp-scale "${A1_KP_SCALE:-0.85}" \
    --kd-scale "${A1_KD_SCALE:-1.05}" \
    --stand-height "${A1_TROT_STAND_HEIGHT:-0.30}" \
    --lift "${A1_TROT_LIFT:-0.04}" \
    --step-sec "${A1_TROT_STEP_SEC:-0.25}" | tee "${LOG_DIR}/execute.log"

echo "logs: ${LOG_DIR}"
