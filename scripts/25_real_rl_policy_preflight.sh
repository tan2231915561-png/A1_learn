#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${A1_BASE_ROOT}/real/unitree_sdk_rl/build/a1_rl_policy_real"
CHECK_BIN="${A1_BASE_ROOT}/real/unitree_sdk_rl/build/policy_offline_check"
MODEL_DIR="${GOGO_A1_POLICY_MODEL_DIR:-${A1_BASE_ROOT}/src_manifest/gogo_a1_policy_model_5625}"
ROBOT_UP_IP="${A1_ROBOT_UP_IP:-192.168.123.161}"
ROBOT_MCU_IP="${A1_ROBOT_MCU_IP:-192.168.123.10}"
ROBOT_USER="${A1_ROBOT_SSH_USER:-unitree}"
RUNNING_ON_ROBOT_UP=0
if ip -br addr | grep -Fq "${ROBOT_UP_IP}/"; then
    RUNNING_ON_ROBOT_UP=1
fi

a1_print_header "Preflight Gogo A1 RL policy runtime"

if [[ ! -x "${BIN}" || ! -x "${CHECK_BIN}" ]]; then
    echo "Missing RL runtime build output. Building now."
    bash "${SCRIPT_DIR}/21_build_unitree_sdk_rl.sh"
fi

a1_require_executable "${BIN}"
a1_require_executable "${CHECK_BIN}"

for path in "${MODEL_DIR}/a1_policy_model_fp32.h" "${MODEL_DIR}/a1_policy_model_fp32.c" "${MODEL_DIR}/policy_fp32_report.json"; do
    if [[ ! -f "${path}" ]]; then
        echo "Missing policy asset: ${path}" >&2
        exit 1
    fi
done

"${CHECK_BIN}"

echo
echo "Checking robot network reachability."
ping -c 2 -W 1 "${ROBOT_UP_IP}"
ping -c 2 -W 1 "${ROBOT_MCU_IP}"

echo
if [[ "${RUNNING_ON_ROBOT_UP}" == "1" ]]; then
    echo "Running on ${ROBOT_UP_IP}; skipping SSH port check to self."
else
    echo "Checking SSH port on ${ROBOT_UP_IP}."
    if ! timeout 2 bash -lc "</dev/tcp/${ROBOT_UP_IP}/22" >/dev/null 2>&1; then
        echo "Cannot reach SSH on ${ROBOT_UP_IP}:22" >&2
        exit 1
    fi
fi

echo
echo "Read-only process check."
if [[ "${RUNNING_ON_ROBOT_UP}" == "1" ]]; then
    SSH_OUTPUT="$(echo HOSTNAME=$(hostname); ip -br addr; ps -ef | grep -E '[A]1_sport|[k]eep_program' || true; ss -uapn 2>/dev/null | grep -E '8007|8008|8082|192\.168\.123' || true)"
else
    echo "If prompted, use the robot SSH password. This command only reads hostname, IPs, and process/socket state."
    SSH_OUTPUT="$(ssh -tt \
        -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/tmp/a1_known_hosts \
        -o ConnectTimeout=5 \
        "${ROBOT_USER}@${ROBOT_UP_IP}" \
        'echo HOSTNAME=$(hostname); ip -br addr; ps -ef | grep -E "[A]1_sport|[k]eep_program" || true; ss -uapn 2>/dev/null | grep -E "8007|8008|8082|192\.168\.123" || true')"
fi
echo "${SSH_OUTPUT}"

if grep -Eq '(^|[[:space:]])(\./)?A1_sport([[:space:]]|$)' <<< "${SSH_OUTPUT}"; then
    echo
    echo "BLOCK: A1_sport is still running on ${ROBOT_UP_IP}." >&2
    echo "Run: python3 scripts/04_stop_a1_sport.py" >&2
    exit 2
fi

echo
echo "PASS real RL policy preflight completed."
