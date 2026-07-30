#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CHECK_BIN="${A1_BASE_ROOT}/real/unitree_sdk_rl/build/policy_offline_check"

if [[ ! -x "${CHECK_BIN}" ]]; then
  bash "${SCRIPT_DIR}/21_build_unitree_sdk_rl.sh"
fi

"${CHECK_BIN}"
