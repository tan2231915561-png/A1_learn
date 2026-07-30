#!/usr/bin/env python3
"""Fail-closed, read-only A1 low-level ownership preflight."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Callable


LOCAL_LOW_LEVEL_SENDERS = frozenset(
    {
        "a1_pace_collect_real",
        "a1_rl_policy_real",
        "a1_ik_stand_real_probe",
        "a1_height_sine_damping_real_probe",
        "a1_standup_trot_real_probe",
        "example_position",
        "example_walk",
    }
)
REMOTE_PROCESS_COMMAND = "ps -eo pid=,user=,args="
SCRIPT_INTERPRETERS = frozenset(
    {"bash", "dash", "python", "python3", "sh"}
)


class OwnershipPreflightError(RuntimeError):
    """A process inventory could not prove exclusive low-level ownership."""


class OwnershipCheck:
    """One fresh, read-only local and UP-board ownership inventory."""

    __slots__ = ("local_competing_senders", "remote_active_owners")

    def __init__(
        self,
        local_competing_senders: tuple[str, ...],
        remote_active_owners: tuple[str, ...],
    ) -> None:
        self.local_competing_senders = local_competing_senders
        self.remote_active_owners = remote_active_owners

    @property
    def passed(self) -> bool:
        return not self.local_competing_senders and not self.remote_active_owners

    @property
    def detail(self) -> str:
        if self.local_competing_senders:
            return "competing local low-level sender"
        if self.remote_active_owners:
            return "A1 UP-board owner is still running"
        return "exclusive A1 low-level ownership"


def process_argv_basenames(process_line: str) -> tuple[str, ...]:
    fields = process_line.strip().split(maxsplit=2)
    if len(fields) != 3:
        return ()
    try:
        arguments = shlex.split(fields[2], posix=True)
    except ValueError:
        return ()
    if not arguments:
        return ()
    names = [Path(arguments[0]).name]
    if names[0] in SCRIPT_INTERPRETERS:
        for argument in arguments[1:]:
            if argument in {"-c", "-m"}:
                break
            if argument.startswith("-"):
                continue
            names.append(Path(argument).name)
            break
    return tuple(names)


def read_local_processes() -> str:
    try:
        completed = subprocess.run(
            ["ps", "-eo", "pid=,user=,args="],
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise OwnershipPreflightError(
            f"cannot read local process ownership: {error}"
        ) from error
    if completed.returncode != 0:
        raise OwnershipPreflightError(
            "local process inventory failed: " + completed.stderr.strip()
        )
    return completed.stdout


def read_remote_processes() -> str:
    robot_ip = os.environ.get("A1_ROBOT_UP_IP", "192.168.123.161")
    robot_user = os.environ.get("A1_ROBOT_SSH_USER", "unitree")
    command = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=no",
        "-o",
        "NumberOfPasswordPrompts=1",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "ConnectionAttempts=1",
        "-o",
        "StrictHostKeyChecking=ask",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "GlobalKnownHostsFile=/dev/null",
        "-o",
        "UpdateHostKeys=no",
        f"{robot_user}@{robot_ip}",
        REMOTE_PROCESS_COMMAND,
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise OwnershipPreflightError(
            f"cannot read UP-board process ownership: {error}"
        ) from error
    if completed.returncode != 0:
        raise OwnershipPreflightError(
            "UP-board process inventory failed: " + completed.stderr.strip()
        )
    return completed.stdout


def process_pid(process_line: str) -> int | None:
    fields = process_line.strip().split(maxsplit=1)
    if not fields:
        return None
    try:
        pid = int(fields[0])
    except ValueError:
        return None
    return pid if pid > 0 else None


def local_competitors(
    process_text: str,
    excluded_local_pids: tuple[int, ...] = (),
) -> list[str]:
    excluded_pids = frozenset(
        pid
        for pid in excluded_local_pids
        if type(pid) is int and pid > 0
    )
    competitors: list[str] = []
    for line in process_text.splitlines():
        basenames = process_argv_basenames(line)
        if LOCAL_LOW_LEVEL_SENDERS.intersection(basenames):
            if process_pid(line) in excluded_pids:
                continue
            competitors.append(line.strip())
    return competitors


def remote_owners(process_text: str) -> list[str]:
    owners: list[str] = []
    for line in process_text.splitlines():
        basenames = process_argv_basenames(line)
        if "A1_sport" in basenames or any(
            name.startswith("keep_program") for name in basenames
        ):
            owners.append(line.strip())
    return owners


def check_exclusive_ownership(
    local_reader: Callable[[], str] = read_local_processes,
    remote_reader: Callable[[], str] = read_remote_processes,
    excluded_local_pids: tuple[int, ...] = (),
) -> OwnershipCheck:
    """Read both inventories and return their fail-closed ownership result.

    Reader injection keeps this logic reusable by an external watchdog without
    giving the collector process any process or network inspection work.
    """

    local_processes = local_reader()
    remote_processes = remote_reader()
    return OwnershipCheck(
        local_competing_senders=tuple(
            local_competitors(local_processes, excluded_local_pids)
        ),
        remote_active_owners=tuple(remote_owners(remote_processes)),
    )


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments:
        print("usage: 03_check_real_ownership.py", file=sys.stderr)
        return 2

    try:
        ownership = check_exclusive_ownership(
            lambda: read_local_processes(),
            lambda: read_remote_processes(),
        )
    except OwnershipPreflightError as error:
        print(f"BLOCK ownership preflight: {error}", file=sys.stderr)
        return 1

    if ownership.local_competing_senders:
        print("BLOCK competing local low-level sender:", file=sys.stderr)
        print("\n".join(ownership.local_competing_senders), file=sys.stderr)
        return 2
    if ownership.remote_active_owners:
        print("BLOCK A1 UP-board owner is still running:", file=sys.stderr)
        print("\n".join(ownership.remote_active_owners), file=sys.stderr)
        return 2

    print("PASS exclusive A1 low-level ownership preflight")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
