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
BUILD_SCRIPT="${SCRIPT_DIR}/21_build_unitree_sdk_rl.sh"
BUILD_DIR="${A1_BASE_ROOT}/real/unitree_sdk_rl/build"
BINARY="${BUILD_DIR}/a1_pace_collect_real"

if [[ "${OUTPUT_DIR}" != /* ]]; then
  echo "output directory must be absolute" >&2
  exit 2
fi
if [[ -e "${OUTPUT_DIR}" || -L "${OUTPUT_DIR}" ]]; then
  echo "output directory must not already exist: ${OUTPUT_DIR}" >&2
  exit 2
fi
if [[ ! -d "${OUTPUT_PARENT}" || ! -w "${OUTPUT_PARENT}" ]]; then
  echo "output parent directory must exist and be writable: ${OUTPUT_PARENT}" >&2
  exit 2
fi
if [[ ! -f "${BUILD_SCRIPT}" ]]; then
  echo "collector build entry point is missing: ${BUILD_SCRIPT}" >&2
  exit 1
fi

bash "${BUILD_SCRIPT}" --target a1_pace_collect_real
if [[ ! -x "${BINARY}" ]]; then
  echo "collector binary was not built: ${BINARY}" >&2
  exit 1
fi

"${BINARY}" --simulate --output-dir "${OUTPUT_DIR}"
(
  set -o noclobber
  "${BINARY}" --describe-trial > "${OUTPUT_DIR}/trial_descriptor.json"
)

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
    or status.get("collection_mode") != "simulation"
):
    raise SystemExit("simulation collection status is not accepted")
PY

echo "PASS A1 PACE raw collector dry-run"
echo "Raw collection: ${OUTPUT_DIR}"
echo "Next: bind simulation audit evidence, then run scripts/30_a1_pace_finalize_trial.sh --simulation"
