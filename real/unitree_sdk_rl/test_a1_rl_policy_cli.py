#!/usr/bin/env python3
"""No-transport characterization tests for the existing A1 policy CLI."""

import os
from pathlib import Path
import subprocess
import sys


def run(binary, *args):
    env = os.environ.copy()
    for name in ("GOGO_TELEOP_VX", "GOGO_TELEOP_VY", "GOGO_TELEOP_WZ"):
        env.pop(name, None)
    return subprocess.run(
        [str(binary), *args],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        universal_newlines=True,
        timeout=5,
    )


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


policy = Path(os.path.abspath(sys.argv[1]))
offline = Path(os.path.abspath(sys.argv[2]))
require(policy.is_file(), "policy binary does not exist")
require(offline.is_file(), "offline binary does not exist")

help_result = run(policy, "--help")
require(help_result.returncode == 0, "--help did not exit successfully")
for text in (
    "--execute               Send low-level position commands",
    "--confirm YES           Required with --execute",
    "Without --execute this program reads LowState and runs policy dry-run only.",
    ):
        require(text in help_result.stdout, "missing help contract: {}".format(text))

for args, expected in (
    (("--execute",), "--execute requires --confirm YES"),
    (("--execute", "--confirm", "NO"), "--execute requires --confirm YES"),
    (("--damping-only",), "--damping-only requires --execute --confirm YES"),
    (("--unknown-option",), "Unknown option: --unknown-option"),
    (("--execute", "--confirm", "YES", "--duration", "0"),
     "Invalid duration or stand-sec"),
):
    result = run(policy, *args)
    require(result.returncode == 2, "unsafe CLI case returned {}: {}".format(result.returncode, args))
    require(expected in result.stderr, "missing CLI rejection for {}: {}".format(args, expected))

offline_result = run(offline)
require(offline_result.returncode == 0, "policy offline check failed")
expected_offline = (
    "PASS policy_offline_check checksum=0x3e298892 obs_dim=47 action_dim=12 "
    "max_abs_action=0.624238 target0=-0.152132 target1=0.769406 "
    "target2=-1.219093 default0=-0.100000\n"
)
require(offline_result.stdout == expected_offline,
        "normalized policy offline output changed")
require(offline_result.stderr == "", "policy offline check wrote stderr")

linkage = subprocess.run(
    ["ldd", "-r", str(policy)],
    check=False,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    universal_newlines=True,
    timeout=5,
)
require(linkage.returncode == 0, "policy runtime ldd -r failed")
require("undefined symbol:" not in linkage.stdout + linkage.stderr,
        "policy runtime has unresolved symbols")
require("liblcm.so.1" in linkage.stdout,
        "policy runtime is not explicitly linked to the Unitree LCM runtime")

print("PASS a1_rl_policy_cli")
