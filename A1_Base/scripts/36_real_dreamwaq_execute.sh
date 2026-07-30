#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/real/unitree_sdk_rl/build/a1_dreamwaq_policy_real"
[[ "${A1_CONFIRM_RL_POLICY:-}" == "YES" ]] || { echo "Set A1_CONFIRM_RL_POLICY=YES" >&2; exit 2; }
bash "${ROOT}/scripts/34_real_dreamwaq_preflight.sh"
RUN=("${BIN}")
if [[ "$(id -u)" -ne 0 ]]; then
  if [[ -n "${A1_SUDO_PASSWORD:-}" ]]; then
    RUN=(sudo -S -p '' "${BIN}")
    exec 3<<<"${A1_SUDO_PASSWORD}"
  else
    RUN=(sudo "${BIN}")
  fi
fi
ARGS=(--execute --confirm YES --duration "${A1_RL_DURATION:-3600}" \
  --stand-sec "${A1_RL_STAND_SEC:-6}" --kp-scale "${A1_RL_KP_SCALE:-1}" --kd-scale "${A1_RL_KD_SCALE:-1}" \
  --target-lowpass-hz "${A1_RL_TARGET_LOWPASS_HZ:-12}" --action-rate "${A1_RL_ACTION_RATE:-0}" \
  --teleop-file "${A1_RL_TELEOP_FILE:-/tmp/a1_rl_teleop_cmd.txt}" --teleop-poll-sec 0.03 \
  --teleop-timeout-sec "${A1_RL_TELEOP_TIMEOUT_SEC:-1}" --wait-command-before-policy --prime-damping)
if [[ -n "${A1_SUDO_PASSWORD:-}" && "$(id -u)" -ne 0 ]]; then
  "${RUN[@]}" "${ARGS[@]}" <&3
else
  exec "${RUN[@]}" "${ARGS[@]}"
fi
