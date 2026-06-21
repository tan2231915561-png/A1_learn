#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${A1_BASE_ROOT}"
python3 examples/mujoco_walk/mujoco_position_walk_viewer.py "$@"
