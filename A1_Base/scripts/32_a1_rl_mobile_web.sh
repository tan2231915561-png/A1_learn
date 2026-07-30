#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "== A1 RL mobile web controller =="
echo "This exposes low-level A1 RL controls over HTTP on the robot WiFi network."
echo "Start it only when the robot is physically supported and E-stop or power cutoff is ready."
echo

exec python3 "${A1_BASE_ROOT}/tools/a1_rl_mobile_web.py" \
  --bind "${A1_RL_MOBILE_WEB_BIND:-0.0.0.0}" \
  --port "${A1_RL_MOBILE_WEB_PORT:-8088}" \
  "$@"
