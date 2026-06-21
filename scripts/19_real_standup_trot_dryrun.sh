#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

LOG_DIR="$(a1_log_dir real_standup_trot_dryrun)"
a1_source_ws
a1_require_executable "${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_standup_trot_real_probe"

a1_print_header "Dry-run A1 standup + 5s in-place diagonal trot plan"

"${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_standup_trot_real_probe" \
    --dry-run \
    --max-step-dq "${A1_TROT_MAX_STEP_DQ:-0.018}" \
    --min-abs-det "${A1_TROT_MIN_ABS_DET:-0.001}" \
    --joint-limit-tol "${A1_JOINT_LIMIT_TOL:-0.06}" \
    --kp-scale "${A1_KP_SCALE:-0.85}" \
    --kd-scale "${A1_KD_SCALE:-1.05}" \
    --stand-height "${A1_TROT_STAND_HEIGHT:-0.30}" \
    --lift "${A1_TROT_LIFT:-0.04}" \
    --step-sec "${A1_TROT_STEP_SEC:-0.25}" | tee "${LOG_DIR}/dryrun.log"

echo "logs: ${LOG_DIR}"
