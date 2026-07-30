#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "== A1 RL WiFi stand-up GUI =="
echo "This will stop A1_sport on the robot UP board, check LowState, then start low-level RL control."
echo "Robot must be physically supported and E-stop or power cutoff must be ready."
echo

exec python3 "${A1_BASE_ROOT}/tools/a1_rl_wifi_stand_gui.py" "$@"
