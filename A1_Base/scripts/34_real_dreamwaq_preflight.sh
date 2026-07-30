#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/real/unitree_sdk_rl/build/a1_dreamwaq_policy_real"
[[ -x "${BIN}" ]] || bash "${ROOT}/scripts/33_build_dreamwaq_real.sh"
! ldd "${BIN}" | grep -q 'not found'
ping -c 2 -W 1 "${A1_ROBOT_MCU_IP:-192.168.123.10}"
if pgrep -af '[A]1_sport|[k]eep_program_alive'; then
  echo "BLOCK: Unitree high-level controller still owns the robot" >&2
  exit 2
fi
echo "PASS DreamWaQ real preflight"
