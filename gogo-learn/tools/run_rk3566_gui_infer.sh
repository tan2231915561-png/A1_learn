#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_PATH="${ISAACLAB_PATH:-/home/cb/IsaacLab}"
POLICY_HOST="${POLICY_HOST:-192.168.11.102}"
POLICY_PORT="${POLICY_PORT:-9090}"
SOCKET_TIMEOUT="${SOCKET_TIMEOUT:-0.2}"
WARMUP_TIMEOUT="${WARMUP_TIMEOUT:-5.0}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/outputs}"
LOG="${LOG:-${LOG_DIR}/rk3566_gui_infer_$(date +%Y%m%d_%H%M%S).log}"

mkdir -p "${LOG_DIR}"

if [[ "${XDG_SESSION_TYPE:-}" != "x11" ]]; then
    echo "[GOGO] warning: current session is '${XDG_SESSION_TYPE:-unknown}', Xorg/X11 is recommended for smooth IsaacSim GUI." >&2
fi

cd "${REPO_ROOT}"

env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
    setsid "${ISAACLAB_PATH}/isaaclab.sh" -p \
    training/isaaclab_rk3566_bridge_play.py \
    --fast_gui \
    --policy_host "${POLICY_HOST}" \
    --policy_port "${POLICY_PORT}" \
    --socket_timeout "${SOCKET_TIMEOUT}" \
    --warmup_timeout "${WARMUP_TIMEOUT}" \
    "$@" > "${LOG}" 2>&1 < /dev/null &

PID=$!
echo "PID=${PID}"
echo "LOG=${LOG}"
