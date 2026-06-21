#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

LOG_DIR="$(a1_log_dir real_ik_stand_dryrun)"
a1_source_ws
a1_require_executable "${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_ik_stand_real_probe"

a1_print_header "Dry-run guarded IK stand plan"

"${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_ik_stand_real_probe" \
    --dry-run \
    ${A1_IGNORE_PLANNING_GUARDS:+--ignore-planning-guards} \
    --stand-ratio "${A1_STAND_RATIO:-1.0}" \
    --steps "${A1_STAND_STEPS:-20}" \
    --max-step-dq "${A1_MAX_STEP_DQ:-0.09}" \
    --max-total-dq "${A1_MAX_TOTAL_DQ:-1.10}" \
    --kp-scale "${A1_KP_SCALE:-0.65}" \
    --kd-scale "${A1_KD_SCALE:-0.85}" | tee "${LOG_DIR}/dryrun.log"

echo "logs: ${LOG_DIR}"
