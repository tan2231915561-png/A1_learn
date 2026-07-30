#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${A1_BASE_ROOT}/real/unitree_sdk_rl/build/a1_rl_policy_real"
LOG_DIR="$(a1_log_dir real_rl_policy_execute)"

a1_require_executable "${BIN}"

a1_print_header "Execute Gogo A1 RL policy through Unitree low-level SDK"
echo "This sends low-level MIT position commands to all 12 A1 motors."
echo "Robot must be physically supported, A1_sport stopped, and E-stop/remote power cutoff ready."
echo "Run scripts/25_real_rl_policy_preflight.sh and confirm A1_sport is stopped before executing."
echo "Run scripts/22_real_rl_policy_dryrun.sh first."
echo "Set A1_CONFIRM_RL_POLICY=YES to execute."

if [[ "${A1_CONFIRM_RL_POLICY:-}" != "YES" ]]; then
    echo "Refusing to execute."
    echo "Example:"
    echo "  A1_CONFIRM_RL_POLICY=YES GOGO_TELEOP_VX=0.1 ${BASH_SOURCE[0]}"
    exit 2
fi

if [[ "${A1_RL_AUTO_STOP_A1_SPORT:-YES}" == "YES" || "${A1_RL_AUTO_STOP_A1_SPORT:-}" == "1" ]]; then
    echo "Stopping A1_sport/keep_alive before low-level RL execute."
    a1_run_with_sudo_if_needed pkill -TERM -f '[k]eep_program_alive|[k]eep_program_alive.sh|[s]tart.sh' || true
    a1_run_with_sudo_if_needed pkill -TERM -f '[A]1_sport' || true
    sleep 1
    a1_run_with_sudo_if_needed pkill -KILL -f '[k]eep_program_alive|[k]eep_program_alive.sh|[s]tart.sh' || true
    a1_run_with_sudo_if_needed pkill -KILL -f '[A]1_sport' || true
    sleep 1
fi

bash "${SCRIPT_DIR}/25_real_rl_policy_preflight.sh"

LATENCY_ARGS=()
if [[ "${A1_RL_LATENCY_STATS:-0}" == "1" || "${A1_RL_LATENCY_STATS:-}" == "YES" ]]; then
  LATENCY_ARGS+=(--latency-stats)
fi
if [[ -n "${A1_RL_LATENCY_LOG_EVERY:-}" ]]; then
  LATENCY_ARGS+=(--latency-log-every "${A1_RL_LATENCY_LOG_EVERY}")
fi

TRACE_ARGS=()
if [[ "${A1_RL_TRACE:-0}" == "1" || "${A1_RL_TRACE:-}" == "YES" || -n "${A1_RL_TRACE_DIR:-}" ]]; then
  TRACE_DIR="${A1_RL_TRACE_DIR:-${LOG_DIR}/trace_$(date +%Y%m%d_%H%M%S)}"
  mkdir -p "${TRACE_DIR}"
  echo "Onboard trace dir: ${TRACE_DIR}"
  TRACE_ARGS+=(--trace-dir "${TRACE_DIR}")
  if [[ -n "${A1_RL_TRACE_LOWLEVEL_DECIMATION:-}" ]]; then
    TRACE_ARGS+=(--trace-lowlevel-decimation "${A1_RL_TRACE_LOWLEVEL_DECIMATION}")
  fi
fi

TELEOP_ARGS=()
if [[ -n "${A1_RL_TELEOP_FILE:-}" ]]; then
  mkdir -p "$(dirname "${A1_RL_TELEOP_FILE}")"
  printf 'vx=%.6f\nvy=%.6f\nwz=%.6f\n' \
    "${GOGO_TELEOP_VX:-0.0}" "${GOGO_TELEOP_VY:-0.0}" "${GOGO_TELEOP_WZ:-0.0}" \
    > "${A1_RL_TELEOP_FILE}"
  TELEOP_ARGS+=(--teleop-file "${A1_RL_TELEOP_FILE}")
  TELEOP_ARGS+=(--teleop-poll-sec "${A1_RL_TELEOP_POLL_SEC:-0.03}")
  TELEOP_ARGS+=(--teleop-timeout-sec "${A1_RL_TELEOP_TIMEOUT_SEC:-1.0}")
fi

WAIT_COMMAND_ARGS=()
if [[ "${A1_RL_WAIT_COMMAND_BEFORE_POLICY:-0}" == "1" || "${A1_RL_WAIT_COMMAND_BEFORE_POLICY:-}" == "YES" ]]; then
  WAIT_COMMAND_ARGS+=(--wait-command-before-policy)
fi

a1_run_with_sudo_if_needed "${BIN}" \
  --execute \
  --confirm YES \
  --duration "${A1_RL_DURATION:-10}" \
  --stand-sec "${A1_RL_STAND_SEC:-3}" \
  --stand-ratio "${A1_RL_STAND_RATIO:-1.0}" \
  --hold-sec "${A1_RL_HOLD_SEC:-0}" \
  --vx "${GOGO_TELEOP_VX:-0.0}" \
  --vy "${GOGO_TELEOP_VY:-0.0}" \
  --wz "${GOGO_TELEOP_WZ:-0.0}" \
  --kp-scale "${A1_RL_KP_SCALE:-1.0}" \
  --kd-scale "${A1_RL_KD_SCALE:-1.0}" \
  --target-lowpass-hz "${A1_RL_TARGET_LOWPASS_HZ:-12}" \
  --action-rate "${A1_RL_ACTION_RATE:-0}" \
  --startup-wait "${A1_RL_STARTUP_WAIT:-2}" \
  --initial-joint-margin "${A1_RL_INITIAL_JOINT_MARGIN:-0.08}" \
  --gait-start-threshold "${A1_RL_GAIT_START_THRESHOLD:-0.05}" \
  --damping-kd "${A1_RL_DAMPING_KD:-4.0}" \
  --max-roll "${A1_RL_MAX_ROLL:-0.85}" \
  --max-pitch "${A1_RL_MAX_PITCH:-0.85}" \
  --max-motor-temp-c "${A1_RL_MAX_MOTOR_TEMP_C:-75}" \
  --max-tracking-error "${A1_RL_MAX_TRACKING_ERROR:-1.20}" \
  --power-protect "${A1_RL_POWER_PROTECT:-1}" \
  --log-every-policy "${A1_RL_LOG_EVERY_POLICY:-25}" \
  "${TELEOP_ARGS[@]}" \
  "${WAIT_COMMAND_ARGS[@]}" \
  "${LATENCY_ARGS[@]}" \
  "${TRACE_ARGS[@]}" \
  --prime-damping | tee "${LOG_DIR}/execute.log"
