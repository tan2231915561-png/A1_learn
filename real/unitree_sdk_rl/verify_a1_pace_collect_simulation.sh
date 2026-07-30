#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -x "$1" ]]; then
  echo "usage: $0 /path/to/a1_pace_collect_real" >&2
  exit 2
fi

binary="$1"
temporary="$(mktemp -d)"
help_trace_file="${temporary}/help-network.trace"
simulation_trace_file="${temporary}/simulation-network.trace"
output_directory="${temporary}/collection"
trap 'rm -rf "$temporary"' EXIT

if ! strace -f -qq -e trace=network -o "$help_trace_file" \
  "$binary" --help >/dev/null; then
  echo "A1 PACE help failed under strace" >&2
  exit 1
fi

if [[ -s "$help_trace_file" ]]; then
  echo "network syscall observed during A1 PACE help" >&2
  cat "$help_trace_file" >&2
  exit 1
fi

if ! strace -f -qq -e trace=network -o "$simulation_trace_file" \
  "$binary" --simulate --output-dir "$output_directory" >/dev/null; then
  echo "A1 PACE simulation failed under strace" >&2
  exit 1
fi

if [[ -s "$simulation_trace_file" ]]; then
  echo "network syscall observed during A1 PACE simulation" >&2
  cat "$simulation_trace_file" >&2
  exit 1
fi

if [[ ! -f "${output_directory}/collection.csv" ||
      ! -f "${output_directory}/collection.status.json" ]]; then
  echo "simulation artifacts are missing" >&2
  exit 1
fi

echo "PASS a1_pace_collect_simulation_isolation"
