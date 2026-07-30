#!/usr/bin/env bash
set -euo pipefail

OBSERVER="$(realpath "$1")"
SENDER="$(realpath "$2")"
WORK_DIR="$(mktemp -d)"
trap 'jobs -pr | xargs -r kill 2>/dev/null || true; rm -rf -- "$WORK_DIR"' EXIT

BASE_PORT=$((43000 + ($$ % 800) * 8))

assert_no_outbound() {
  local trace="$1"
  if grep -Eq 'send(to|msg|mmsg)?\(' "$trace"; then
    echo "observer made an outbound network syscall" >&2
    cat "$trace" >&2
    exit 1
  fi
}

POSITIVE_PORT=$BASE_PORT
POSITIVE_SOURCE=$((POSITIVE_PORT + 1))
POSITIVE_REPORT="${WORK_DIR}/positive.json"
POSITIVE_TRACE="${WORK_DIR}/positive.trace"
"$SENDER" \
  --source-port "$POSITIVE_SOURCE" \
  --destination-port "$POSITIVE_PORT" \
  --startup-delay-ms 150 \
  --count 500 \
  --period-us 2000 &
SENDER_PID=$!
sleep 0.05
strace -f -qq -e trace=network -o "$POSITIVE_TRACE" \
  "$OBSERVER" \
    --duration 0.8 \
    --output "$POSITIVE_REPORT" \
    --local-port "$POSITIVE_PORT" \
    --source-ip 127.0.0.1 \
    --source-port "$POSITIVE_SOURCE" \
    --receive-timeout-ms 5 \
    --startup-timeout-ms 500
wait "$SENDER_PID"
assert_no_outbound "$POSITIVE_TRACE"

python3 - "$POSITIVE_REPORT" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="ascii") as stream:
    report = json.load(stream)
assert report["schema_version"] == "a1_pace_receive_only_timing/v1"
assert report["status"] == "PASS"
assert report["physical_motion_authorized"] is False
assert report["transport_mode"] == "posix_receive_only"
assert report["peer_filter_mode"] == "connected_udp"
assert report["send_api_linked"] is False
assert report["runtime_outbound_proof_required"] is True
assert report["scheduled_wake_lateness_available"] is False
assert report["low_state_wire_size_bytes"] == 771
assert report["low_state_tick_unit"] == "us"
assert report["requested_duration_s"] == 0.8
assert report["valid_packets"] >= report["minimum_valid_packets"]
assert report["length_rejections"] == 0
assert report["wire_rejections"] == 0
assert report["duplicate_ticks"] == 0
assert report["backward_ticks"] == 0
assert report["dominant_forward_tick_step_us"] == 2000
assert all(report["checks"].values())
PY

WRONG_PORT=$((BASE_PORT + 2))
WRONG_SOURCE=$((WRONG_PORT + 1))
WRONG_REPORT="${WORK_DIR}/wrong-source.json"
"$SENDER" \
  --source-port $((WRONG_SOURCE + 1)) \
  --destination-port "$WRONG_PORT" \
  --startup-delay-ms 50 \
  --count 100 \
  --period-us 2000 &
SENDER_PID=$!
set +e
"$OBSERVER" \
  --duration 0.2 \
  --output "$WRONG_REPORT" \
  --local-port "$WRONG_PORT" \
  --source-ip 127.0.0.1 \
  --source-port "$WRONG_SOURCE" \
  --receive-timeout-ms 5 \
  --startup-timeout-ms 300
WRONG_STATUS=$?
set -e
wait "$SENDER_PID"
[[ "$WRONG_STATUS" -eq 1 ]]
python3 - "$WRONG_REPORT" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="ascii"))
assert r["status"] == "FAIL" and r["received_datagrams"] == 0
PY

SHORT_PORT=$((BASE_PORT + 4))
SHORT_SOURCE=$((SHORT_PORT + 1))
SHORT_REPORT="${WORK_DIR}/short.json"
"$SENDER" \
  --source-port "$SHORT_SOURCE" \
  --destination-port "$SHORT_PORT" \
  --startup-delay-ms 50 \
  --count 100 \
  --period-us 2000 \
  --wire-bytes 100 &
SENDER_PID=$!
set +e
"$OBSERVER" \
  --duration 0.2 \
  --output "$SHORT_REPORT" \
  --local-port "$SHORT_PORT" \
  --source-ip 127.0.0.1 \
  --source-port "$SHORT_SOURCE" \
  --receive-timeout-ms 5 \
  --startup-timeout-ms 300
SHORT_STATUS=$?
set -e
wait "$SENDER_PID"
[[ "$SHORT_STATUS" -eq 1 ]]
python3 - "$SHORT_REPORT" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="ascii"))
assert r["status"] == "FAIL"
assert r["length_rejections"] > 0 and r["valid_packets"] == 0
PY

SLOW_PORT=$((BASE_PORT + 6))
SLOW_SOURCE=$((SLOW_PORT + 1))
SLOW_REPORT="${WORK_DIR}/slow.json"
"$SENDER" \
  --source-port "$SLOW_SOURCE" \
  --destination-port "$SLOW_PORT" \
  --startup-delay-ms 50 \
  --count 70 \
  --period-us 10000 \
  --tick-step-us 10000 &
SENDER_PID=$!
set +e
"$OBSERVER" \
  --duration 0.4 \
  --output "$SLOW_REPORT" \
  --local-port "$SLOW_PORT" \
  --source-ip 127.0.0.1 \
  --source-port "$SLOW_SOURCE" \
  --receive-timeout-ms 20 \
  --startup-timeout-ms 300
SLOW_STATUS=$?
set -e
wait "$SENDER_PID"
[[ "$SLOW_STATUS" -eq 1 ]]
python3 - "$SLOW_REPORT" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="ascii"))
assert r["status"] == "FAIL"
assert not r["checks"]["packet_count"] or not r["checks"]["receive_period"]
PY

VARIABLE_PORT=$((BASE_PORT + 8))
VARIABLE_SOURCE=$((VARIABLE_PORT + 1))
VARIABLE_REPORT="${WORK_DIR}/variable-tick.json"
"$SENDER" \
  --source-port "$VARIABLE_SOURCE" \
  --destination-port "$VARIABLE_PORT" \
  --startup-delay-ms 50 \
  --count 250 \
  --period-us 2000 \
  --tick-step-us 2000 \
  --alternate-tick-step-us 3000 &
SENDER_PID=$!
set +e
"$OBSERVER" \
  --duration 0.4 \
  --output "$VARIABLE_REPORT" \
  --local-port "$VARIABLE_PORT" \
  --source-ip 127.0.0.1 \
  --source-port "$VARIABLE_SOURCE" \
  --receive-timeout-ms 5 \
  --startup-timeout-ms 300
VARIABLE_STATUS=$?
set -e
wait "$SENDER_PID"
[[ "$VARIABLE_STATUS" -eq 1 ]]
python3 - "$VARIABLE_REPORT" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="ascii"))
assert r["status"] == "FAIL" and not r["checks"]["stable_tick_step"]
PY

echo "PASS a1_pace_observer_loopback"
