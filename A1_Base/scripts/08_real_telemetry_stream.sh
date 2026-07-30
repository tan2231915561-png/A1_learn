#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

LOG_DIR="$(a1_log_dir real_telemetry)"
a1_source_ws
a1_require_executable "${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_telemetry_stream"

a1_print_header "Stream real A1 LowState telemetry"
"${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_telemetry_stream" | tee "${LOG_DIR}/telemetry.log"

