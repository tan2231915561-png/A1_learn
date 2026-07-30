#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 (--simulation|--physical) ABSOLUTE_RAW_OUTPUT_DIRECTORY ABSOLUTE_EVIDENCE_DIRECTORY ROBOT_SERIAL" >&2
  exit 2
fi

MODE="$1"
OUTPUT_DIR="$2"
EVIDENCE_DIR="$3"
ROBOT_SERIAL="$4"
case "${MODE}" in
  --simulation|--physical)
    ;;
  *)
    echo "mode must be --simulation or --physical" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ "${MODE}" == "--physical" ]]; then
  for override_name in \
    A1_PACE_A1_BASE_ROOT \
    A1_PACE_COLLECTOR_BINARY \
    ISAACLAB_SH \
    ISAACLAB_ROOT \
    A1_PACE_GOGO_ROOT \
    PACE_REPO_ROOT \
    UNITREE_LEGGED_SDK_ROOT \
    A1_PACE_JSONSCHEMA_PATH; do
    if [[ -v "${override_name}" ]]; then
      echo "${override_name} is only permitted for simulation finalization" >&2
      exit 2
    fi
  done
fi
A1_BASE_ROOT="${A1_PACE_A1_BASE_ROOT:-${DEFAULT_A1_BASE_ROOT}}"
OUTPUT_PARENT="$(dirname -- "${OUTPUT_DIR}")"
OUTPUT_BASENAME="$(basename -- "${OUTPUT_DIR}")"
BUILD_DIR="${A1_BASE_ROOT}/real/unitree_sdk_rl/build"
BINARY="${A1_PACE_COLLECTOR_BINARY:-${BUILD_DIR}/a1_pace_collect_real}"
PROVENANCE_TOOL="${A1_BASE_ROOT}/tools/build_a1_pace_real_provenance.py"
PROVENANCE_DIR="${OUTPUT_PARENT}/.${OUTPUT_BASENAME}.provenance"
ISAACLAB_SH="${ISAACLAB_SH:-/home/changba01/IsaacLab/isaaclab.sh}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/changba01/IsaacLab}"
GOGO_ROOT="${A1_PACE_GOGO_ROOT:-/home/changba01/worktrees/gogo-learn-a1-pace}"
PACE_REPO_ROOT="${PACE_REPO_ROOT:-/home/changba01/pace-sim2real}"
UNITREE_SDK_ROOT="${UNITREE_LEGGED_SDK_ROOT:-/home/changba01/A1_Base-main/external/unitree_legged_sdk_v3.3.1}"
JSONSCHEMA_PATH="${A1_PACE_JSONSCHEMA_PATH:-/home/changba01/anaconda3/envs/env_isaaclab/lib/python3.11/site-packages}"
DESCRIPTOR="${OUTPUT_DIR}/trial_descriptor.json"
CSV_PATH="${OUTPUT_DIR}/collection.csv"
STATUS_PATH="${OUTPUT_DIR}/collection.status.json"
PRECOLLECTION_EVIDENCE_SNAPSHOT="${OUTPUT_DIR}/precollection_evidence.json"
ARTIFACT="${OUTPUT_DIR}/chirp_data.pt"
CONVERSION_REPORT="${OUTPUT_DIR}/conversion.report.json"

if [[ "${OUTPUT_DIR}" != /* || "${EVIDENCE_DIR}" != /* ]]; then
  echo "raw output and evidence directories must be absolute" >&2
  exit 2
fi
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
require_no_symlink_directory "${OUTPUT_DIR}" "raw output"
require_no_symlink_directory "${EVIDENCE_DIR}" "evidence"
if [[ -z "${ROBOT_SERIAL}" ]]; then
  echo "robot serial must be non-empty" >&2
  exit 2
fi
for required_path in \
  "${BINARY}" \
  "${PROVENANCE_TOOL}" \
  "${ISAACLAB_SH}" \
  "${DESCRIPTOR}" \
  "${CSV_PATH}" \
  "${STATUS_PATH}"; do
  if [[ ! -f "${required_path}" || -L "${required_path}" ]]; then
    echo "required regular file is unavailable: ${required_path}" >&2
    exit 1
  fi
done
if [[ ! -x "${BINARY}" || ! -x "${ISAACLAB_SH}" || ! -d "${GOGO_ROOT}" ||
      ! -d "${PACE_REPO_ROOT}" || ! -d "${ISAACLAB_ROOT}" ||
      ! -d "${UNITREE_SDK_ROOT}" || ! -d "${JSONSCHEMA_PATH}" ]]; then
  echo "official converter or provenance runtime is unavailable" >&2
  exit 1
fi
if [[ "${MODE}" == "--physical" &&
      ( ! -f "${PRECOLLECTION_EVIDENCE_SNAPSHOT}" || -L "${PRECOLLECTION_EVIDENCE_SNAPSHOT}" ) ]]; then
  echo "physical precollection evidence snapshot is unavailable: ${PRECOLLECTION_EVIDENCE_SNAPSHOT}" >&2
  exit 2
fi
for output_path in \
  "${PROVENANCE_DIR}" \
  "${OUTPUT_DIR}/manifest.json" \
  "${OUTPUT_DIR}/realized_plan.json" \
  "${ARTIFACT}" \
  "${CONVERSION_REPORT}"; do
  if [[ -e "${output_path}" || -L "${output_path}" ]]; then
    echo "finalization output already exists: ${output_path}" >&2
    exit 2
  fi
done

python3 - "${STATUS_PATH}" "${MODE}" <<'PY'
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


expected_collection_mode = {
    "--simulation": "simulation",
    "--physical": "execute",
}[sys.argv[2]]
status = json.loads(
    Path(sys.argv[1]).read_text(encoding="utf-8"),
    object_pairs_hook=unique_object,
)
if (
    status.get("status") != "PASS"
    or status.get("trial_valid") is not True
    or status.get("collection_mode") != expected_collection_mode
):
    raise SystemExit("collection status does not match finalization mode")
PY

BINARY_SHA256="$(sha256sum -- "${BINARY}" | awk '{print $1}')"
PACE_WORKTREE_HEAD="$(git -C "${PACE_REPO_ROOT}" rev-parse HEAD)"
if [[ "${MODE}" == "--simulation" ]]; then
  EXACT_COMMAND="$(python3 - "${BINARY}" "${OUTPUT_DIR}" "${BINARY_SHA256}" "${PACE_WORKTREE_HEAD}" <<'PY'
import shlex
import sys

binary, output_dir, binary_sha256, pace_head = sys.argv[1:]
argv = [binary, "--simulate", "--output-dir", output_dir]
print(
    f"COLLECTOR_BINARY_SHA256={binary_sha256} "
    f"PACE_WORKTREE_HEAD={pace_head} {shlex.join(argv)}"
)
PY
)"
else
  COMMAND_RECORD="${OUTPUT_DIR}/collection.command.json"
  if [[ ! -f "${COMMAND_RECORD}" || -L "${COMMAND_RECORD}" ]]; then
    echo "physical command record is unavailable: ${COMMAND_RECORD}" >&2
    exit 2
  fi
  EXACT_COMMAND="$(python3 - "${COMMAND_RECORD}" "${BINARY}" "${OUTPUT_DIR}" "${BINARY_SHA256}" "${PACE_WORKTREE_HEAD}" <<'PY'
from pathlib import Path
import json
import shlex
import sys


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate command record key: {key}")
        result[key] = value
    return result


record_path = Path(sys.argv[1])
binary, output_dir, binary_sha256, pace_head = sys.argv[2:]
record = json.loads(record_path.read_text(encoding="ascii"), object_pairs_hook=unique_object)
if set(record) != {
    "schema_version", "collector", "argv", "collector_pid", "collector_sha256",
}:
    raise SystemExit("watchdog command record keys do not match")
argv = record["argv"]
if (
    record["schema_version"] != "a1_pace_watchdog_command/v1"
    or record["collector"] != binary
    or not isinstance(argv, list)
    or not all(isinstance(value, str) for value in argv)
    or type(record["collector_pid"]) is not int
    or record["collector_pid"] <= 0
    or not isinstance(record["collector_sha256"], str)
    or len(record["collector_sha256"]) != 64
    or any(character not in "0123456789abcdef" for character in record["collector_sha256"])
    or argv[0] != binary
    or argv[-3:] != ["--output-dir", output_dir, "--reserved-output-dir"]
):
    raise SystemExit("watchdog command record does not bind this raw collection")
if record["collector_sha256"] != binary_sha256:
    raise SystemExit("collector binary changed after collection")
print(
    f"COLLECTOR_BINARY_SHA256={binary_sha256} "
    f"PACE_WORKTREE_HEAD={pace_head} {shlex.join(argv)}"
)
PY
)"
fi

PROVENANCE_MODE=()
PRECOLLECTION_SNAPSHOT=()
if [[ "${MODE}" == "--simulation" ]]; then
  PROVENANCE_MODE=(--simulation)
else
  PRECOLLECTION_SNAPSHOT=(
    --precollection-evidence-snapshot "${PRECOLLECTION_EVIDENCE_SNAPSHOT}"
  )
fi
python3 "${PROVENANCE_TOOL}" "${PROVENANCE_MODE[@]}" "${PRECOLLECTION_SNAPSHOT[@]}" \
  --descriptor "${DESCRIPTOR}" \
  --csv "${CSV_PATH}" \
  --status "${STATUS_PATH}" \
  --evidence-dir "${EVIDENCE_DIR}" \
  --robot-serial "${ROBOT_SERIAL}" \
  --exact-command "${EXACT_COMMAND}" \
  --a1-base-root "${A1_BASE_ROOT}" \
  --gogo-root "${GOGO_ROOT}" \
  --pace-root "${PACE_REPO_ROOT}" \
  --isaaclab-root "${ISAACLAB_ROOT}" \
  --unitree-sdk-root "${UNITREE_SDK_ROOT}" \
  --collector-binary "${BINARY}" \
  --output-dir "${PROVENANCE_DIR}"

ln -- "${PROVENANCE_DIR}/manifest.json" "${OUTPUT_DIR}/manifest.json"
ln -- "${PROVENANCE_DIR}/realized_plan.json" "${OUTPUT_DIR}/realized_plan.json"

PYTHONPATH="${GOGO_ROOT}" \
A1_PACE_JSONSCHEMA_PATH="${JSONSCHEMA_PATH}" \
"${ISAACLAB_SH}" -p -m gogo_learn.pace.convert_trial \
  --raw-csv "${CSV_PATH}" \
  --manifest "${PROVENANCE_DIR}/manifest.json" \
  --trial-plan "${PROVENANCE_DIR}/realized_plan.json" \
  --output "${ARTIFACT}" \
  --report "${CONVERSION_REPORT}" \
  --contracts-dir "${GOGO_ROOT}/contracts"

python3 - "${CONVERSION_REPORT}" "${CSV_PATH}" \
  "${PROVENANCE_DIR}/manifest.json" "${PROVENANCE_DIR}/realized_plan.json" \
  "${ARTIFACT}" <<'PY'
from pathlib import Path
import hashlib
import json
import sys


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


report_path, csv_path, manifest_path, plan_path, artifact_path = map(Path, sys.argv[1:])
report = json.loads(report_path.read_text(encoding="ascii"))
expected = {
    "raw_csv_sha256": sha256(csv_path),
    "manifest_sha256": sha256(manifest_path),
    "trial_plan_sha256": sha256(plan_path),
    "output_sha256": sha256(artifact_path),
}
if report.get("status") != "PASS" or any(
    report.get(key) != value for key, value in expected.items()
):
    raise SystemExit("official conversion report does not bind the accepted output")
PY

echo "PASS A1 PACE official trial finalization"
echo "Raw collection: ${OUTPUT_DIR}"
echo "Official PACE tensor: ${ARTIFACT}"
echo "Conversion report: ${CONVERSION_REPORT}"
