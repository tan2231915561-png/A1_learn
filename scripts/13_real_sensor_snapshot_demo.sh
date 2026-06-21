#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

LOG_DIR="$(a1_log_dir real_sensor_snapshot)"
a1_source_ws
a1_require_executable "${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_sensor_snapshot_real_demo"

a1_print_header "Read real A1 sensor snapshot through passive low-level UDP"
echo "This is a low-level passive read demo. Stop A1_sport first and do not run another low-level client."

"${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_sensor_snapshot_real_demo" \
    --samples "${A1_SENSOR_SNAPSHOT_SAMPLES:-20}" \
    --stride "${A1_SENSOR_SNAPSHOT_STRIDE:-10}" \
    | tee "${LOG_DIR}/sensor_snapshot.log"
