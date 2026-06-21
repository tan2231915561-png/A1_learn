#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

a1_print_header "Build A1 Noetic real-robot workspace"
a1_source_ros
cd "${A1_NOETIC_WS}"

catkin_make \
  -DROBOT_TYPE=A1 \
  -DSIMULATION=OFF \
  -DREAL_ROBOT=ON \
  -DPLATFORM=amd64

