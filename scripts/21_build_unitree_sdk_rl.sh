#!/usr/bin/env bash
set -euo pipefail

BUILD_TARGETS=()
if [[ $# -eq 0 ]]; then
  BUILD_TARGETS=(a1_rl_policy_real policy_offline_check)
elif [[ $# -eq 2 && "$1" == "--target" && \
  ( "$2" == "a1_pace_collect_real" || "$2" == "a1_joint_chirp_collect_real" || \
    "$2" == "a1_rl_policy_real" || "$2" == "policy_offline_check" ) ]]; then
  BUILD_TARGETS=("$2")
else
  echo "usage: $0 [--target a1_rl_policy_real|policy_offline_check|a1_pace_collect_real|a1_joint_chirp_collect_real]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RL_DIR="${A1_BASE_ROOT}/real/unitree_sdk_rl"
BUILD_DIR="${RL_DIR}/build"

if [[ -z "${UNITREE_LEGGED_SDK_ROOT:-}" ]]; then
  if [[ -d /home/unitree/unitree_legged_sdk ]]; then
    UNITREE_LEGGED_SDK_ROOT="/home/unitree/unitree_legged_sdk"
  else
    UNITREE_LEGGED_SDK_ROOT="/home/changba01/A1_Base-main/external/unitree_legged_sdk_v3.3.1"
  fi
fi
if [[ -z "${UNITREE_LCM_ROOT:-}" ]]; then
  if [[ -d /home/unitree/lcm-1.4.0 ]]; then
    UNITREE_LCM_ROOT="/home/unitree/lcm-1.4.0"
  else
    UNITREE_LCM_ROOT="/home/changba01/A1_Base-main/external/lcm-local"
  fi
fi
GOGO_A1_POLICY_MODEL_DIR="${GOGO_A1_POLICY_MODEL_DIR:-${A1_BASE_ROOT}/src_manifest/gogo_a1_policy_model_5625}"

echo "== Build Unitree SDK real A1 RL runtime =="
echo "Runtime: ${RL_DIR}"
echo "Unitree SDK: ${UNITREE_LEGGED_SDK_ROOT}"
echo "Unitree LCM: ${UNITREE_LCM_ROOT}"
echo "Policy model: ${GOGO_A1_POLICY_MODEL_DIR}"

if [[ "${A1_RL_TOUCH_SOURCES_BEFORE_BUILD:-1}" == "1" ]]; then
  for src in \
    "${RL_DIR}/a1_rl_policy_real.cpp" \
    "${RL_DIR}/policy_offline_check.cpp" \
    "${RL_DIR}/gogo_policy_fp32.c"; do
    [[ -e "${src}" ]] && touch "${src}"
  done
fi

mkdir -p "${BUILD_DIR}"
(
  cd "${BUILD_DIR}"
  cmake "${RL_DIR}" \
    -DUNITREE_LEGGED_SDK_ROOT="${UNITREE_LEGGED_SDK_ROOT}" \
    -DUNITREE_LCM_ROOT="${UNITREE_LCM_ROOT}" \
    -DGOGO_A1_POLICY_MODEL_DIR="${GOGO_A1_POLICY_MODEL_DIR}"
  for target in "${BUILD_TARGETS[@]}"; do
    cmake --build . --target "${target}"
  done
)

echo
for target in "${BUILD_TARGETS[@]}"; do
  echo "Built target: ${target}"
done
