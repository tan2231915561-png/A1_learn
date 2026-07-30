#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/real/unitree_sdk_rl/build/a1_dreamwaq_policy_real"
RUN=("${BIN}")
if [[ "$(id -u)" -ne 0 ]]; then
  if [[ -n "${A1_SUDO_PASSWORD:-}" ]]; then
    RUN=(sudo -S -p '' "${BIN}")
    exec 3<<<"${A1_SUDO_PASSWORD}"
  else
    RUN=(sudo "${BIN}")
  fi
fi
if [[ -n "${A1_SUDO_PASSWORD:-}" && "$(id -u)" -ne 0 ]]; then
  "${RUN[@]}" --duration "${A1_RL_DURATION:-10}" --stand-sec "${A1_RL_STAND_SEC:-0}" --startup-wait "${A1_RL_STARTUP_WAIT:-3}" \
    --vx "${GOGO_TELEOP_VX:-0}" --vy "${GOGO_TELEOP_VY:-0}" --wz "${GOGO_TELEOP_WZ:-0}" \
    ${A1_RL_PRIME_DAMPING:+--prime-damping} --latency-stats <&3
  exit $?
fi
exec "${RUN[@]}" --duration "${A1_RL_DURATION:-10}" --stand-sec "${A1_RL_STAND_SEC:-0}" --startup-wait "${A1_RL_STARTUP_WAIT:-3}" \
  --vx "${GOGO_TELEOP_VX:-0}" --vy "${GOGO_TELEOP_VY:-0}" --wz "${GOGO_TELEOP_WZ:-0}" \
  ${A1_RL_PRIME_DAMPING:+--prime-damping} --latency-stats
