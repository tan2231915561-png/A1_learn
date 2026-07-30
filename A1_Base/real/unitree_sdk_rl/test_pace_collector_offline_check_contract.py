#!/usr/bin/env python3
"""Structural contract for the core-only PACE collector offline check."""

from pathlib import Path
import re


SOURCE_DIR = Path(__file__).resolve().parent
SOURCE = SOURCE_DIR / "pace_collector_offline_check.cpp"
CMAKE = SOURCE_DIR / "CMakeLists.txt"
ISOLATION = SOURCE_DIR / "verify_pace_collector_offline_isolation.sh"
COLLECTOR_SOURCE = SOURCE_DIR.parent.parent / "core" / "src" / "pace_collector.cpp"
TARGET = "pace_collector_offline_check"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


require(SOURCE.is_file(), f"missing offline check source: {SOURCE}")
source_text = SOURCE.read_text(encoding="utf-8")
source_lower = source_text.lower()

for forbidden in (
    "sys/socket.h",
    "arpa/inet.h",
    "netinet/",
    "winsock",
    "unitree_legged_sdk",
):
    require(forbidden not in source_lower, f"forbidden dependency: {forbidden}")

network_call = re.search(
    r"\b(socket|bind|connect|listen|accept|accept4|send|sendto|sendmsg|sendmmsg|"
    r"recv|recvfrom|recvmsg|recvmmsg|getaddrinfo|wsastartup)\s*\(",
    source_text,
    flags=re.IGNORECASE,
)
require(network_call is None,
        f"forbidden network API: {network_call.group(1) if network_call else ''}")

require(COLLECTOR_SOURCE.is_file(),
        f"missing collector source: {COLLECTOR_SOURCE}")
collector_text = COLLECTOR_SOURCE.read_text(encoding="utf-8")
collector_lower = collector_text.lower()
for forbidden_header in (
    "<cstdio>", "<fstream>", "<iostream>", "<stdio.h>",
    "<unistd.h>", "<fcntl.h>",
):
    require(forbidden_header not in collector_lower,
            f"collector callback includes synchronous I/O header: {forbidden_header}")
sync_io_call = re.search(
    r"\b(open|openat|fopen|freopen|write|fwrite|printf|fprintf|fflush|"
    r"fsync|fdatasync)\s*\(",
    collector_text,
    flags=re.IGNORECASE,
)
require(sync_io_call is None,
        "collector callback contains synchronous I/O API: "
        f"{sync_io_call.group(1) if sync_io_call else ''}")

require("kVirtualCycles = 15000" in source_text,
        "15000-cycle contract is missing")
require("kFitRows = 10000" in source_text,
        "10000-fit-row contract is missing")
require("kFaultScenarioCount = 17" in source_text,
        "17 fault scenarios are not frozen")
require('"--stress-seconds"' in source_text and '"30"' in source_text,
        "--stress-seconds 30 must be parsed explicitly")
require("full_telemetry_valid" in source_text and
        "final_command_valid" in source_text,
        "full telemetry rows are not validated")
require("class FakeCommandSink" in source_text and
        "sink.consume" in source_text and
        "sink.consume_safety" in source_text,
        "offline transactions do not pass through the fake sink")
require("PostArmAllocationGuard" in source_text,
        "post-arm allocation instrumentation is missing")
require("PaceProtectionSequence::PositionLimitThenPowerProtect" in source_text,
        "ordered PositionLimit-to-PowerProtect path is missing")
for fault_name in (
    "Sigint", "StaleState", "DuplicateTick", "NonfiniteState",
    "MotorTemperature", "TrackingError", "RollPitch", "FootContact",
    "DeadlineMiss", "BufferOverflow", "OwnershipFault",
    "MonitorHeartbeatStale", "JointClamp", "SlewClamp",
    "PowerProtectChanged", "OperatorFixtureStop", "ImuMotion",
):
    require(f"OfflineFaultCase::{fault_name}" in source_text,
            f"offline fault scenario is missing: {fault_name}")
require("collector.complete()" in source_text,
        "terminal collector-state check is missing")
require("collector.trial_valid()" in source_text,
        "trial-validity check is missing")
require('\\\"status\\\":\\\"PASS\\\"' in source_text,
        "machine-readable PASS summary is missing")
require('\\\"fault_scenarios\\\":' in source_text,
        "fault scenario count is missing from PASS summary")
require('\\\"full_telemetry_rows\\\":' in source_text,
        "full telemetry count is missing from PASS summary")
require('\\\"post_arm_allocations\\\":' in source_text and
        '\\\"fake_sink_send_calls\\\":' in source_text,
        "allocation and fake-sink evidence are missing from PASS summary")
require("fake_sink_safety_send_calls" in source_text,
        "immediate safety-send evidence is missing from PASS summary")

require(ISOLATION.is_file(), "final ELF isolation script is missing")
isolation_text = ISOLATION.read_text(encoding="utf-8")
for required_tool in ("ldd", "readelf", "nm -u", "nm -a", "strace"):
    require(required_tool in isolation_text,
            f"final ELF isolation does not use {required_tool}")
require("pace_collector_offline_isolation" in CMAKE.read_text(encoding="utf-8"),
        "final ELF isolation is not registered with CTest")

cmake_text = CMAKE.read_text(encoding="utf-8")
link_match = re.search(
    rf"target_link_libraries\(\s*{TARGET}\s+(.*?)\)",
    cmake_text,
    flags=re.DOTALL,
)
require(link_match is not None, "offline check target has no link contract")
link_tokens = re.findall(r"[A-Za-z0-9_:+.-]+", link_match.group(1))
link_tokens = [token for token in link_tokens
               if token not in {"PRIVATE", "PUBLIC", "INTERFACE"}]
require(link_tokens == ["a1_base_core"],
        f"offline target must link only a1_base_core, got {link_tokens}")

print("pace_collector_offline_contract passed")
