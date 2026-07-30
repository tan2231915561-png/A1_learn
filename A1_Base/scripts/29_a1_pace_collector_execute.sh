#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 ABSOLUTE_NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUTPUT_DIR="$1"
OUTPUT_PARENT="$(dirname -- "${OUTPUT_DIR}")"
OUTPUT_BASENAME="$(basename -- "${OUTPUT_DIR}")"
BUILD_DIR="${A1_BASE_ROOT}/real/unitree_sdk_rl/build"
BINARY="${BUILD_DIR}/a1_pace_collect_real"
WATCHDOG="${SCRIPT_DIR}/a1_pace_ownership_watchdog.py"
PROVENANCE_TOOL="${A1_BASE_ROOT}/tools/build_a1_pace_real_provenance.py"
DESCRIPTOR_PATH="${OUTPUT_PARENT}/.${OUTPUT_BASENAME}.trial_descriptor.json"
COMMAND_RECORD_PATH="${OUTPUT_PARENT}/.${OUTPUT_BASENAME}.collection.command.json"
PRECOLLECTION_EVIDENCE_PATH="${OUTPUT_PARENT}/.${OUTPUT_BASENAME}.precollection_evidence.json"

if [[ -z "${A1_PACE_ROBOT_SERIAL:-}" ]]; then
  echo "A1_PACE_ROBOT_SERIAL must identify the physical robot" >&2
  exit 2
fi
ROBOT_SERIAL="${A1_PACE_ROBOT_SERIAL}"
if [[ -z "${A1_PACE_EVIDENCE_DIR:-}" ]]; then
  echo "A1_PACE_EVIDENCE_DIR must name the physical safety evidence directory" >&2
  exit 2
fi
EVIDENCE_DIR="${A1_PACE_EVIDENCE_DIR}"

require_no_symlink_directory() {
  local candidate="$1"
  local label="$2"
  local resolved=""
  if ! resolved="$(realpath -e -- "${candidate}")"; then
    echo "${label} directory cannot be resolved: ${candidate}" >&2
    exit 2
  fi
  if [[ "${resolved}" != "${candidate}" || ! -d "${candidate}" || -L "${candidate}" ]]; then
    echo "${label} directory must not contain a symlink: ${candidate}" >&2
    exit 2
  fi
}

if [[ "${OUTPUT_DIR}" != /* ]]; then
  echo "output directory must be absolute" >&2
  exit 2
fi
if [[ -e "${OUTPUT_DIR}" || -L "${OUTPUT_DIR}" ]]; then
  echo "output directory must not already exist: ${OUTPUT_DIR}" >&2
  exit 2
fi
require_no_symlink_directory "${OUTPUT_PARENT}" "output parent"
if [[ ! -w "${OUTPUT_PARENT}" ]]; then
  echo "output parent directory must exist and be writable: ${OUTPUT_PARENT}" >&2
  exit 2
fi
if [[ "${EVIDENCE_DIR}" != /* ]]; then
  echo "A1_PACE_EVIDENCE_DIR must be an existing absolute non-symlink directory" >&2
  exit 2
fi
require_no_symlink_directory "${EVIDENCE_DIR}" "A1_PACE_EVIDENCE_DIR"
if ! mkdir --mode=0700 -- "${OUTPUT_DIR}"; then
  echo "cannot reserve output directory: ${OUTPUT_DIR}" >&2
  exit 2
fi
if [[ ! -d "${OUTPUT_DIR}" || -L "${OUTPUT_DIR}" ]]; then
  echo "reserved output directory is unavailable: ${OUTPUT_DIR}" >&2
  exit 2
fi
if [[ ! -x "${BINARY}" || ! -f "${WATCHDOG}" || ! -f "${PROVENANCE_TOOL}" ]]; then
  echo "build the collector and verify the watchdog/provenance tools before execute" >&2
  exit 1
fi
for metadata_path in \
  "${DESCRIPTOR_PATH}" \
  "${COMMAND_RECORD_PATH}" \
  "${PRECOLLECTION_EVIDENCE_PATH}"; do
  if [[ -e "${metadata_path}" || -L "${metadata_path}" ]]; then
    echo "collection metadata path already exists: ${metadata_path}" >&2
    exit 2
  fi
done
(
  set -o noclobber
  "${BINARY}" --describe-trial > "${DESCRIPTOR_PATH}"
)
DESCRIPTOR_SHA256="$(sha256sum -- "${DESCRIPTOR_PATH}" | awk '{print $1}')"
python3 "${PROVENANCE_TOOL}" --preflight-physical-evidence \
  --descriptor "${DESCRIPTOR_PATH}" \
  --evidence-dir "${EVIDENCE_DIR}" \
  --robot-serial "${ROBOT_SERIAL}" \
  --output "${PRECOLLECTION_EVIDENCE_PATH}"

if ! [[ -t 0 && -t 1 ]]; then
  echo "execute requires an interactive stdin and stdout TTY" >&2
  exit 2
fi

echo "Physical readiness checklist:"
echo "  1. Support box is rigid, centered, and securely supports the chassis."
echo "  2. All four feet remain clear of the ground, support box, and cables for the entire collection."
echo "  3. E-stop or immediate power cutoff is in the operator's hand."
echo "  4. Verify full joint-motion clearance from people, tools, and obstacles."
echo "  5. Evidence documents must bind this descriptor SHA-256: ${DESCRIPTOR_SHA256}"
echo
IFS= read -r -p "Type A1_PACE_COLLECT to begin physical raw collection: " CONFIRMATION
if [[ "${CONFIRMATION}" != "A1_PACE_COLLECT" ]]; then
  echo "confirmation rejected" >&2
  exit 2
fi

if ! python3 "${WATCHDOG}" \
  --collector "${BINARY}" \
  --output-dir "${OUTPUT_DIR}" \
  --command-record "${COMMAND_RECORD_PATH}"; then
  echo "Collection failed; raw data will not be finalized." >&2
  exit 1
fi

python3 - "${OUTPUT_DIR}/collection.status.json" <<'PY'
from pathlib import Path
import json
import sys


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate status key: {key}")
        result[key] = value
    return result


status = json.loads(
    Path(sys.argv[1]).read_text(encoding="utf-8"),
    object_pairs_hook=unique_object,
)
if (
    status.get("status") != "PASS"
    or status.get("trial_valid") is not True
    or status.get("collection_mode") != "execute"
):
    raise SystemExit("physical collection status is not accepted")
PY

ln -- "${DESCRIPTOR_PATH}" "${OUTPUT_DIR}/trial_descriptor.json"
ln -- "${COMMAND_RECORD_PATH}" "${OUTPUT_DIR}/collection.command.json"
ln -- "${PRECOLLECTION_EVIDENCE_PATH}" "${OUTPUT_DIR}/precollection_evidence.json"

echo "PASS A1 PACE physical raw collection"
echo "Raw collection: ${OUTPUT_DIR}"
echo "After the video marker binds this CSV, finalize with:"
echo "  bash ${SCRIPT_DIR}/30_a1_pace_finalize_trial.sh --physical ${OUTPUT_DIR} ${EVIDENCE_DIR} ${ROBOT_SERIAL}"
