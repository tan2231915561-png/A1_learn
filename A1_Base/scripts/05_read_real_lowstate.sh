#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/a1_base_common.sh"

LOG_DIR="$(a1_log_dir real_lowstate)"
a1_source_ws

a1_print_header "Read real A1 LowState with passive commands"
a1_require_executable "${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_real_read_probe"
"${A1_NOETIC_WS}/devel/lib/unitree_guide/a1_real_read_probe" 500 100 | tee "${LOG_DIR}/lowstate.log"

a1_print_header "Validate 12 joint angles against official A1 ranges"
python3 - "${LOG_DIR}/lowstate.log" "${A1_JOINT_LIMIT_TOL:-0.06}" <<'PY'
import re
import sys

log_path = sys.argv[1]
tol = float(sys.argv[2])
names = [
    "FR_hip", "FR_thigh", "FR_calf",
    "FL_hip", "FL_thigh", "FL_calf",
    "RR_hip", "RR_thigh", "RR_calf",
    "RL_hip", "RL_thigh", "RL_calf",
]
limits = {
    0: (-0.802, 0.802),
    1: (-1.05, 4.19),
    2: (-2.70, -0.916),
}

text = open(log_path, encoding="utf-8", errors="replace").read()
matches = re.findall(r"motor(\d+)\s+q=([-+0-9.eE]+)", text)
values = {}
for idx_s, q_s in matches:
    idx = int(idx_s)
    if 0 <= idx < 12:
        values[idx] = float(q_s)

missing = [i for i in range(12) if i not in values]
if missing:
    print(f"FAIL missing motor q values: {missing}", file=sys.stderr)
    raise SystemExit(1)

ok = True
for idx in range(12):
    q = values[idx]
    lo, hi = limits[idx % 3]
    inside = (lo - tol) <= q <= (hi + tol)
    status = "OK" if inside else "BLOCK"
    print(f"[{status}] {idx:2d} {names[idx]:9s} q={q:+.4f} range=[{lo:+.3f},{hi:+.3f}] tol={tol:.3f}")
    ok = ok and inside

if not ok:
    print("FAIL: one or more joints are outside official A1 range plus tolerance", file=sys.stderr)
    raise SystemExit(2)

print("PASS: all 12 joint angles are within official A1 range plus tolerance")
PY

echo "logs: ${LOG_DIR}"
