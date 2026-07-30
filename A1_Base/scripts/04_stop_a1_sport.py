#!/usr/bin/env python3
"""Stop A1_sport/keep_program on the robot UP board.

This is intentionally a separate explicit action. Run only when the robot is
physically supported and PC low-level control is intended.
"""

import os
import shlex
import sys
import time


ROBOT_UP_IP = os.environ.get("A1_ROBOT_UP_IP", "192.168.123.161")
SSH_USER = os.environ.get("A1_ROBOT_SSH_USER", "unitree")
SSH_PASSWORD = os.environ.get("A1_ROBOT_SSH_PASSWORD", "123")


def sudo_command(command: str) -> str:
    quoted_password = shlex.quote(SSH_PASSWORD)
    return f"printf '%s\\n' {quoted_password} | sudo -S -p '' {command}"


def run(ssh, command: str):
    _, stdout, stderr = ssh.exec_command(command, timeout=15)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    return out, err


def main() -> int:
    try:
        import paramiko
    except Exception as exc:
        print(f"paramiko unavailable: {exc}", file=sys.stderr)
        return 2

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(ROBOT_UP_IP, username=SSH_USER, password=SSH_PASSWORD, timeout=8)

    outputs = []
    errors = []

    for label, command in [
        ("before", "ps -eo pid,user,cmd | grep -E '[A]1_sport|[k]eep_program' || true"),
        ("stop keep-alive term", sudo_command("pkill -TERM -f '[k]eep_program_alive|[k]eep_program_alive.sh|[s]tart.sh' || true")),
        ("stop A1_sport term", sudo_command("pkill -TERM -f '[A]1_sport' || true")),
    ]:
        out, err = run(ssh, command)
        if out.strip():
            outputs.append(f"--- {label} ---\n{out.strip()}")
        if err.strip():
            errors.append(f"--- {label} stderr ---\n{err.strip()}")

    time.sleep(1.0)

    for label, command in [
        ("stop keep-alive kill", sudo_command("pkill -KILL -f '[k]eep_program_alive|[k]eep_program_alive.sh|[s]tart.sh' || true")),
        ("stop A1_sport kill", sudo_command("pkill -KILL -f '[A]1_sport' || true")),
    ]:
        out, err = run(ssh, command)
        if out.strip():
            outputs.append(f"--- {label} ---\n{out.strip()}")
        if err.strip():
            errors.append(f"--- {label} stderr ---\n{err.strip()}")

    time.sleep(1.0)

    for label, command in [
        ("after", "ps -eo pid,user,cmd | grep -E '[A]1_sport|[k]eep_program' || true"),
        ("udp", sudo_command("ss -uapn 2>/dev/null | grep -E '[A]1_sport|8007|8008|8082|192\\.168\\.123' || true")),
    ]:
        out, err = run(ssh, command)
        if out.strip():
            outputs.append(f"--- {label} ---\n{out.strip()}")
        if err.strip():
            errors.append(f"--- {label} stderr ---\n{err.strip()}")

    ssh.close()

    print("\n".join(outputs).strip() or "A1_sport/keep_program not detected after stop command")
    if errors:
        print("\n".join(errors), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
