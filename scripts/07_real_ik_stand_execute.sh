#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

LOG_DIR="$(a1_log_dir real_ik_stand_execute)"
a1_source_ws
a1_require_executable "${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_ik_stand_real_probe"

a1_print_header "Execute slow IK stand through MIT low-level MotorCmd"
echo "This sends low-level position commands to all 12 A1 motors."
echo "Keep the robot supported and keep the remote emergency stop ready."
echo "Set A1_CONFIRM_REAL_STAND=YES to run."
echo "Planning dq guards are ignored in execute mode; SDK PositionLimit/PowerProtect remain enabled."

if [[ "${A1_CONFIRM_REAL_STAND:-}" != "YES" ]]; then
    echo "Refusing to run. Example:"
    echo "  A1_CONFIRM_REAL_STAND=YES ${BASH_SOURCE[0]}"
    exit 2
fi

"${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_ik_stand_real_probe" \
    --execute \
    --ignore-planning-guards \
    --stand-ratio "${A1_STAND_RATIO:-1.0}" \
    --steps "${A1_STAND_STEPS:-20}" \
    --max-step-dq "${A1_MAX_STEP_DQ:-0.09}" \
    --max-total-dq "${A1_MAX_TOTAL_DQ:-1.10}" \
    --cycles-per-step "${A1_CYCLES_PER_STEP:-400}" \
    --hold-cycles "${A1_HOLD_CYCLES:-800}" \
    --kp-scale "${A1_KP_SCALE:-0.65}" \
    --kd-scale "${A1_KD_SCALE:-0.85}" | tee "${LOG_DIR}/execute.log"

echo "logs: ${LOG_DIR}"
