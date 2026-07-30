#!/usr/bin/env python3
"""Contract tests for the real A1 joint chirp collection tool.

The physical UDP path cannot be exercised in CI, so this test checks the
standalone collector contract and, when a built binary is supplied, executes the
no-UDP dry-run path against the real binary.
"""

from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import sys
import tempfile


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if len(sys.argv) == 5:
    binary_arg = sys.argv[1]
    source = Path(sys.argv[2])
    cmake = Path(sys.argv[3])
    build_script = Path(sys.argv[4])
    core_cmake = cmake.parents[1] / "core" / "CMakeLists.txt"
else:
    binary_arg = ""
    here = Path(__file__).resolve().parent
    source = here / "a1_joint_chirp_collect_real.cpp"
    cmake = here / "CMakeLists.txt"
    build_script = here.parents[1] / "scripts" / "21_build_unitree_sdk_rl.sh"
    core_cmake = here.parents[1] / "core" / "CMakeLists.txt"

binary = Path(binary_arg) if binary_arg else None

require(source.is_file(), f"missing chirp collector source: {source}")
require(cmake.is_file(), f"missing CMake file: {cmake}")
require(build_script.is_file(), f"missing build script: {build_script}")
require(core_cmake.is_file(), f"missing core CMake file: {core_cmake}")

source_text = source.read_text(encoding="utf-8")
cmake_text = cmake.read_text(encoding="utf-8")
build_text = build_script.read_text(encoding="utf-8")
core_cmake_text = core_cmake.read_text(encoding="utf-8")

for snippet in (
    "#include <algorithm>",
    "#include <cstdlib>",
    'constexpr const char* kExecuteConfirmation = "A1_JOINT_CHIRP_COLLECT"',
    "--execute --confirm A1_JOINT_CHIRP_COLLECT",
    "--dry-run --output CSV_PATH",
    "__has_include(\"unitree_legged_sdk/safety.h\")",
    "#include \"unitree_legged_sdk/control.h\"",
    "make_unitree_safety()",
    "make_unitree_lowlevel_udp()",
    "new UNITREE_LEGGED_SDK::UDP()",
    "init_unitree_lowcmd",
    "send_status >= 0",
    "startup_prime_sent = send_damping(*udp, sdk_command, 0.0)",
    "validate_collection_motor_state",
    "safety.PositionLimit(sdk_command)",
    "safety.PowerProtect(sdk_command, sdk_state, 1)",
    "write_damping_command",
    "clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME",
    "sample_index,t_monotonic_ns,recv_monotonic_ns,send_monotonic_ns,t_rel_s,stage,chirp_phase_rad,chirp_freq_hz,lowstate_tick,receive_status,send_status,kp,kd",
    "q_des_FR_hip",
    "q_RL_calf",
    "dq_RL_calf",
    "tau_RL_calf",
):
    require(snippet in source_text, f"missing collector source contract: {snippet}")

make_udp_function = source_text[
    source_text.find("std::unique_ptr<UNITREE_LEGGED_SDK::UDP> make_unitree_lowlevel_udp") :
    source_text.find("void init_unitree_lowcmd")
]
require("UNITREE_LEGGED_SDK::UDP(UNITREE_LEGGED_SDK::LOWLEVEL)" not in make_udp_function,
        "stock A1 SDK maps UDP(LOWLEVEL) to the high-level 143-byte send buffer")

receive_function = source_text[
    source_text.find("bool receive_valid_lowstate") :
    source_text.find("int run_describe_config")
]
motor_validation_function = source_text[
    source_text.find("bool validate_collection_motor_state") :
    source_text.find("void send_shutdown_damping")
]
require("empty motor feedback packet" in motor_validation_function,
        "motor validation must reject zero-initialized LowState packets")
require("state.temperature != 0" in motor_validation_function,
        "motor validation must use motor temperature/mode/q evidence, not finite-only checks")
require("std::fabs(static_cast<double>(state.q)) > 1.0e-6" in motor_validation_function,
        "motor validation must reject all-zero motor position packets")
require("receive_status = udp.Recv();" in receive_function,
        "startup receive must call UDP::Recv")
require("udp.GetRecv(sdk_state);" in receive_function,
        "startup receive must copy LowState after Recv")
require(receive_function.find("receive_status = udp.Recv();") <
        receive_function.find("udp.GetRecv(sdk_state);") <
        receive_function.find("validate_collection_motor_state"),
        "startup receive must follow Recv -> GetRecv -> motor-state validation")
require("validate_low_state" not in receive_function,
        "joint chirp collection should not block startup on IMU-only LowState fields")
require("reason = \"udp receive failed\"" not in receive_function,
        "old Unitree SDK may update LowState even when Recv return value is not useful")

execute_function = source_text[
    source_text.find("int run_execute") :
    source_text.find("int main")
]
require(execute_function.find("UnitreeSafetyAdapter safety = make_unitree_safety();") <
        execute_function.find("std::unique_ptr<UNITREE_LEGGED_SDK::UDP> udp = make_unitree_lowlevel_udp();"),
        "stock A1 SDK must construct LOWLEVEL Control/Safety before UDP so UDP uses LowCmd/LowState packet sizes")

require("add_executable(a1_joint_chirp_collect_real" in cmake_text,
        "CMake does not define a1_joint_chirp_collect_real")
for snippet in (
    "cmake_minimum_required(VERSION 3.5)",
    "find_library(UNITREE_LEGGED_SDK_LIBRARY",
    "NAMES unitree_legged_sdk_amd64 unitree_legged_sdk",
    "PATH_SUFFIXES lib lcm",
    "pkg_check_modules(JSONC QUIET json-c)",
    '"${UNITREE_LEGGED_SDK_LIBRARY}"',
):
    require(snippet in cmake_text, f"CMake is not portable to stock A1 board: {snippet}")
require("target_link_directories(" not in cmake_text,
        "CMake 3.5 on the stock A1 board does not support target_link_directories")
require("cmake_minimum_required(VERSION 3.5)" in core_cmake_text,
        "core CMake must support the stock A1 board CMake 3.5")
for link in (
    "a1_unitree_lowlevel_common",
    "${UNITREE_LCM_LIBRARY}",
    "pthread",
):
    require(link in cmake_text, f"collector is not linked with {link}")
require("a1_joint_chirp_collect_real" in build_text,
        "build script cannot target the chirp collector")
for snippet in (
    "/home/unitree/unitree_legged_sdk",
    "/home/unitree/lcm-1.4.0",
    "cmake \"${RL_DIR}\"",
):
    require(snippet in build_text, f"build script does not know stock A1 path: {snippet}")
require("cmake -S" not in build_text and "-B \"${BUILD_DIR}\"" not in build_text,
        "build script still uses CMake -S/-B unsupported by stock A1 CMake 3.5")

if binary is not None and binary_arg not in ("", "none", "None"):
    require(binary.is_file(), f"missing chirp collector binary: {binary}")

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(binary), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )

    help_result = run("--help")
    require(help_result.returncode == 0, "--help did not exit successfully")
    for text in (
        "--dry-run --output CSV_PATH",
        "--execute --confirm A1_JOINT_CHIRP_COLLECT --output CSV_PATH",
        "--hip-amp RAD",
        "--max-accel RAD_PER_S2",
    ):
        require(text in help_result.stdout, f"missing help text: {text}")

    unsafe_result = run("--execute")
    require(unsafe_result.returncode == 2,
            f"unsafe execute returned {unsafe_result.returncode}")
    require("--execute requires --confirm A1_JOINT_CHIRP_COLLECT" in unsafe_result.stderr,
            "unsafe execute did not require exact confirmation")

    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "chirp.csv"
        dry_result = run(
            "--dry-run",
            "--output",
            str(output),
            "--duration",
            "0.02",
            "--f0",
            "0.1",
            "--f1",
            "0.2",
            "--hip-amp",
            "0.01",
            "--thigh-amp",
            "0.01",
            "--calf-amp",
            "0.01",
        )
        require(dry_result.returncode == 0,
                f"dry-run failed: stdout={dry_result.stdout} stderr={dry_result.stderr}")
        rows = list(csv.DictReader(output.open(newline="", encoding="ascii")))
        require(len(rows) == 10, f"expected 10 dry-run rows, got {len(rows)}")
        require(rows[0]["stage"] == "chirp", "dry-run should record chirp stage")
        require("q_des_FR_hip" in rows[0] and "q_RL_calf" in rows[0],
                "dry-run CSV is missing joint columns")

print("PASS a1_joint_chirp_collect_cli")
