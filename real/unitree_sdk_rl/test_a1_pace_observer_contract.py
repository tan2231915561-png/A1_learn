#!/usr/bin/env python3
"""Structural and pre-transport contract for the RX-only observer."""

from pathlib import Path
import re
import subprocess
import sys


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


source = Path(sys.argv[1]).resolve(strict=True)
cmake = Path(sys.argv[2]).resolve(strict=True)
binary = Path(sys.argv[3]).resolve(strict=True)
source_text = source.read_text(encoding="utf-8")

for forbidden in ("LowCmd", "InitCmdData", "SetSend", ".Send(", "->Send(",
                  "send(", "sendto(", "sendmsg(", "sendmmsg("):
    require(forbidden not in source_text,
            f"observer source contains send capability: {forbidden}")
require("recvmsg(receive_socket, &message, MSG_TRUNC)" in source_text,
        "observer does not preserve the UDP datagram length")
require("received != static_cast<ssize_t>(bytes.size())" in source_text,
        "observer does not reject non-exact datagram lengths")
require("validate_a1_lowstate_wire" in source_text,
        "observer does not validate the frozen Unitree wire ABI and CRC")
require("connect(descriptor" in source_text,
        "observer socket is not filtered to the configured source peer")
require("physical_motion_authorized" in source_text and
        "json_object_new_boolean(false)" in source_text,
        "observer report does not deny physical authorization")

cmake_text = cmake.read_text(encoding="utf-8")
require("add_executable(a1_pace_observe" in cmake_text,
        "observer target is missing")
require("a1_unitree_lowstate_wire" in cmake_text,
        "observer does not use the receive-only wire library")
observer_link = re.search(
    r"target_link_libraries\(a1_pace_observe\s+(.*?)\)",
    cmake_text,
    flags=re.DOTALL,
)
require(observer_link is not None, "observer link contract is missing")
require("unitree_legged_sdk" not in observer_link.group(1) and
        "UNITREE_LCM" not in observer_link.group(1),
        "observer links the send-capable Unitree runtime")

help_result = subprocess.run(
    [str(binary), "--help"], check=False, capture_output=True, text=True, timeout=5
)
require(help_result.returncode == 0, "observer --help failed")
require("--output ABSOLUTE_PATH" in help_result.stdout,
        "observer help omits output contract")

for args, expected in (
    (("--duration", "0", "--output", "/tmp/not-created"),
     "invalid observer option range"),
    (("--duration", "1"), "--output must be an absolute path"),
    (("--output", "relative.json"), "--output must be an absolute path"),
):
    result = subprocess.run(
        [str(binary), *args], check=False, capture_output=True, text=True, timeout=5
    )
    require(result.returncode == 2, f"invalid observer CLI was accepted: {args}")
    require(expected in result.stderr,
            f"observer CLI rejection changed for {args}: {expected}")

undefined = subprocess.run(
    ["nm", "-uC", str(binary)], check=True, capture_output=True, text=True, timeout=5
).stdout
for forbidden_symbol in ("UDP::Send", "UDP::SetSend", "UDP::InitCmdData", "LowCmd"):
    require(forbidden_symbol not in undefined,
            f"observer ELF imports send capability: {forbidden_symbol}")

linkage = subprocess.run(
    ["ldd", "-r", str(binary)], check=False, capture_output=True, text=True, timeout=5
)
require(linkage.returncode == 0, "observer ldd -r failed")
require("undefined symbol:" not in linkage.stdout + linkage.stderr,
        "observer has unresolved runtime symbols")
require("unitree_legged_sdk" not in linkage.stdout and "liblcm" not in linkage.stdout,
        "observer loads a send-capable Unitree/LCM runtime")

print("PASS a1_pace_observer_contract")
