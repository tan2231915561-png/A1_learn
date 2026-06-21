#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${A1_BASE_ROOT}/.venv-mujoco"

if ! python3 -m venv "${VENV_DIR}" >/dev/null 2>&1; then
  cat >&2 <<'EOF'
Failed to create Python venv.

Install venv support first:

  sudo apt update
  sudo apt install -y python3-venv

Then rerun:

  bash scripts/15_setup_mujoco_venv.sh
EOF
  exit 1
fi

"${VENV_DIR}/bin/python" -m pip install --upgrade pip
"${VENV_DIR}/bin/python" -m pip install mujoco numpy

cat <<EOF
MuJoCo venv ready:

  source .venv-mujoco/bin/activate
  bash scripts/14_run_mujoco_example.sh --walk-sec 3.0 --min-distance 0.01
EOF

