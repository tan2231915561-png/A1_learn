#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CORE_DIR="${A1_BASE_ROOT}/core"
BUILD_DIR="${CORE_DIR}/build"

echo "== Build platform-independent A1_Base core =="
echo "Core: ${CORE_DIR}"

cmake -S "${CORE_DIR}" -B "${BUILD_DIR}" \
  -DA1_BASE_BUILD_TESTS=ON \
  -DA1_BASE_BUILD_EXAMPLES=ON
cmake --build "${BUILD_DIR}"

echo
echo "== Run core tests =="
cmake --build "${BUILD_DIR}" --target test

echo
echo "== Run offline examples =="
"${BUILD_DIR}/offline_fk_ik"
echo
"${BUILD_DIR}/offline_ik_stand_plan"
echo
"${BUILD_DIR}/offline_height_sine_damping_plan"
