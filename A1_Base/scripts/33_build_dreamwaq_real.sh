#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${ROOT}/real/unitree_sdk_rl/build"
SDK="${UNITREE_LEGGED_SDK_ROOT:-${ROOT}/external/unitree_legged_sdk_v3.3.1}"
MODEL="${DREAMWAQ_A1_POLICY_MODEL_DIR:-${ROOT}/src_manifest/dreamwaq_a1_model_6393}"
LCM_LIBRARY="${UNITREE_LCM_LIBRARY:-}"
if [[ -z "${LCM_LIBRARY}" ]]; then
  LCM_LIBRARY="$(find /usr/lib "${BUILD}/lcm_local/root/usr/lib" -name 'liblcm.so' -print -quit 2>/dev/null || true)"
fi
test -f "${LCM_LIBRARY}"
cmake -S "${ROOT}/real/unitree_sdk_rl" -B "${BUILD}" \
  -DUNITREE_LEGGED_SDK_ROOT="${SDK}" -DUNITREE_LCM_LIBRARY="${LCM_LIBRARY}" \
  -DUNITREE_LCM_ROOT="$(dirname "${LCM_LIBRARY}")" \
  -DDREAMWAQ_A1_POLICY_MODEL_DIR="${MODEL}" \
  -DDREAMWAQ_A1_POLICY_SOURCE_DIR="${ROOT}/real/unitree_sdk_rl"
cmake --build "${BUILD}" --target a1_dreamwaq_policy_real -- -j"$(nproc)"
