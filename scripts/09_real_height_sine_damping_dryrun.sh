#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

LOG_DIR="$(a1_log_dir real_height_sine_damping_dryrun)"
a1_source_ws
a1_require_executable "${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_height_sine_damping_real_probe"

a1_print_header "Dry-run guarded A1 height sine damping plan"

"${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_height_sine_damping_real_probe" \
    --dry-run \
    --max-step-dq "${A1_HEIGHT_MAX_STEP_DQ:-0.0035}" \
    --min-abs-det "${A1_HEIGHT_MIN_ABS_DET:-0.003}" \
    --joint-limit-tol "${A1_JOINT_LIMIT_TOL:-0.06}" \
    --kp-scale "${A1_KP_SCALE:-0.45}" \
    --kd-scale "${A1_KD_SCALE:-0.75}" | tee "${LOG_DIR}/dryrun.log"

echo "logs: ${LOG_DIR}"
