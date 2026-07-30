#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SDK_DIR="${A1_BASE_ROOT}/sdk"
BUILD_DIR="${SDK_DIR}/build"

echo "== Build A1_Base developer SDK =="
echo "SDK: ${SDK_DIR}"

cmake -S "${SDK_DIR}" -B "${BUILD_DIR}" \
  -DA1_BASE_SDK_BUILD_TESTS=ON \
  -DA1_BASE_SDK_BUILD_EXAMPLES=ON \
  -DA1_BASE_SDK_BUILD_REALSENSE="${A1_BASE_SDK_BUILD_REALSENSE:-OFF}"
cmake --build "${BUILD_DIR}"

echo
echo "== Run SDK tests =="
cmake --build "${BUILD_DIR}" --target test

echo
echo "== Run SDK mock demo =="
"${BUILD_DIR}/sensor_snapshot_mock_demo"

if [[ "${A1_BASE_SDK_BUILD_REALSENSE:-OFF}" == "ON" ]]; then
  echo
  echo "== RealSense examples built =="
  echo "${BUILD_DIR}/d435_depth_demo"
  echo "${BUILD_DIR}/d435i_imu_demo"

  if [[ "${A1_BASE_RUN_REALSENSE_DEMOS:-OFF}" == "ON" ]]; then
    echo
    echo "== Run RealSense D435/D435i depth demo =="
    "${BUILD_DIR}/d435_depth_demo"

    echo
    echo "== Run RealSense D435i IMU demo =="
    "${BUILD_DIR}/d435i_imu_demo"
  else
    echo "Set A1_BASE_RUN_REALSENSE_DEMOS=ON to run hardware camera demos."
  fi
fi
