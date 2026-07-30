#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Send A1 RL teleop commands to the robot UP board over WiFi.

The real-policy runtime polls a small file on the robot:

    vx=0.100000
    vy=0.000000
    wz=0.000000

This tool updates that file over SSH. In interactive mode it also sends a
heartbeat so the runtime can zero commands if the WiFi control link drops.
"""

from __future__ import print_function

import argparse
import os
import posixpath
import select
import shlex
import socket
import subprocess
import sys
import termios
import time
import tty
from pathlib import Path


DEFAULT_HOST = "192.168.123.161"
DEFAULT_USER = "unitree"
DEFAULT_TELEOP_FILE = "/tmp/a1_rl_teleop_cmd.txt"
DEFAULT_PROXY = "/home/cb/gogo-learn/tools/ssh_bind_interface_proxy.py"
DEFAULT_INTERFACE = os.environ.get("A1_WIFI_IFACE", "auto")

MAX_VX = 1.90
MAX_VY = 0.75
MAX_WZ = 1.10


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def command_payload(vx, vy, wz):
    return "vx={:.6f}\nvy={:.6f}\nwz={:.6f}\n".format(vx, vy, wz)


def list_up_interfaces():
    try:
        out = subprocess.check_output(
            ["ip", "-br", "addr"],
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
            timeout=2,
        )
    except Exception:
        return []
    names = []
    for line in out.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[1] == "UP" and fields[0] != "lo":
            names.append(fields[0])
    return names


def can_connect_on_interface(ifname, host, port):
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.8)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, ifname.encode() + b"\0")
        sock.connect((host, port))
        sock.close()
        return True
    except Exception:
        return False


def detect_route_interface(host):
    try:
        out = subprocess.check_output(
            ["ip", "route", "get", host],
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
            timeout=2,
        )
    except Exception:
        return ""
    tokens = out.split()
    for index, token in enumerate(tokens[:-1]):
        if token == "dev":
            return tokens[index + 1]
    return ""


def resolve_interface(interface, host):
    if not interface:
        return ""
    if interface == "auto":
        route_if = detect_route_interface(host)
        candidates = []
        if route_if:
            candidates.append(route_if)
        for ifname in list_up_interfaces():
            if ifname not in candidates:
                candidates.append(ifname)
        for ifname in candidates:
            if can_connect_on_interface(ifname, host, 22):
                return ifname
        return route_if
    return interface


def build_ssh_command(args):
    dest = "{}@{}".format(args.user, args.host) if args.user else args.host
    cmd = [
        "ssh",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout={}".format(args.connect_timeout),
    ]
    interface = resolve_interface(args.interface, args.host)
    if interface:
        proxy = Path(args.proxy)
        if not proxy.exists():
            raise RuntimeError("Proxy script not found: {}".format(proxy))
        proxy_cmd = "python3 {} {} %h %p".format(
            shlex.quote(str(proxy)),
            shlex.quote(interface),
        )
        cmd.extend(["-o", "ProxyCommand={}".format(proxy_cmd)])
    if args.identity_file:
        cmd.extend(["-i", args.identity_file])
    cmd.append(dest)
    return cmd


def send_command(args, vx, vy, wz, quiet=False):
    vx = clamp(float(vx), -MAX_VX, MAX_VX)
    vy = clamp(float(vy), -MAX_VY, MAX_VY)
    wz = clamp(float(wz), -MAX_WZ, MAX_WZ)
    payload = command_payload(vx, vy, wz)

    remote_dir = posixpath.dirname(args.teleop_file) or "."
    quoted_dir = shlex.quote(remote_dir)
    quoted_path = shlex.quote(args.teleop_file)
    remote_cmd = (
        "mkdir -p {dir} && tmp={path}.$$ && "
        "cat > \"$tmp\" && mv \"$tmp\" {path}"
    ).format(dir=quoted_dir, path=quoted_path)

    if args.dry_run:
        print(payload, end="")
        return vx, vy, wz

    ssh_cmd = build_ssh_command(args)
    proc = subprocess.Popen(
        ssh_cmd + [remote_cmd],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    try:
        out, err = proc.communicate(payload, timeout=args.ssh_timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise RuntimeError("SSH command timed out after {:.1f}s".format(args.ssh_timeout))

    if proc.returncode != 0:
        detail = (err or out or "").strip()
        raise RuntimeError("SSH command failed with code {}: {}".format(proc.returncode, detail))

    if not quiet:
        print("sent vx={:.3f} vy={:.3f} wz={:.3f} -> {}:{}".format(
            vx, vy, wz, args.host, args.teleop_file
        ))
    return vx, vy, wz


class RawTerminal(object):
    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old_settings = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, exc_type, exc, tb):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)


def read_key(timeout):
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        return None
    ch = sys.stdin.read(1)
    if ch == "\x1b":
        seq = ch
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], 0.002)
            if not ready:
                break
            seq += sys.stdin.read(1)
        return seq
    return ch


def print_interactive_help(args):
    print("Interactive WiFi teleop")
    print("  w/s or Up/Down     vx +/- {:.2f} m/s".format(args.step_vx))
    print("  a/d                vy +/- {:.2f} m/s".format(args.step_vy))
    print("  q/e or Left/Right  wz +/- {:.2f} rad/s".format(args.step_wz))
    print("  space              zero command")
    print("  r                  resend current command")
    print("  x                  zero and exit")
    print("  Ctrl-C             zero and exit")


def interactive_loop(args):
    if not sys.stdin.isatty():
        raise RuntimeError("--interactive requires a terminal")

    vx = clamp(args.vx, -MAX_VX, MAX_VX)
    vy = clamp(args.vy, -MAX_VY, MAX_VY)
    wz = clamp(args.wz, -MAX_WZ, MAX_WZ)
    print_interactive_help(args)
    next_heartbeat = 0.0
    dirty = True

    try:
        with RawTerminal():
            while True:
                now = time.monotonic()
                timeout = max(0.0, min(args.heartbeat, next_heartbeat - now))
                key = read_key(timeout)
                if key is not None:
                    if key in ("w", "W", "\x1b[A"):
                        vx = clamp(vx + args.step_vx, -MAX_VX, MAX_VX)
                        dirty = True
                    elif key in ("s", "S", "\x1b[B"):
                        vx = clamp(vx - args.step_vx, -MAX_VX, MAX_VX)
                        dirty = True
                    elif key in ("a", "A"):
                        vy = clamp(vy + args.step_vy, -MAX_VY, MAX_VY)
                        dirty = True
                    elif key in ("d", "D"):
                        vy = clamp(vy - args.step_vy, -MAX_VY, MAX_VY)
                        dirty = True
                    elif key in ("q", "Q", "\x1b[D"):
                        wz = clamp(wz + args.step_wz, -MAX_WZ, MAX_WZ)
                        dirty = True
                    elif key in ("e", "E", "\x1b[C"):
                        wz = clamp(wz - args.step_wz, -MAX_WZ, MAX_WZ)
                        dirty = True
                    elif key == " ":
                        vx = 0.0
                        vy = 0.0
                        wz = 0.0
                        dirty = True
                    elif key in ("r", "R"):
                        dirty = True
                    elif key in ("x", "X", "\x03"):
                        send_command(args, 0.0, 0.0, 0.0)
                        return 0

                now = time.monotonic()
                if dirty or now >= next_heartbeat:
                    send_command(args, vx, vy, wz, quiet=(not dirty))
                    dirty = False
                    next_heartbeat = now + args.heartbeat
    except KeyboardInterrupt:
        send_command(args, 0.0, 0.0, 0.0)
        return 130
    finally:
        if args.zero_on_exit:
            try:
                send_command(args, 0.0, 0.0, 0.0, quiet=True)
            except Exception as exc:
                print("failed to send zero on exit: {}".format(exc), file=sys.stderr)
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Send A1 RL teleop command over WiFi")
    parser.add_argument("--host", default=os.environ.get("A1_ROBOT_UP_IP", DEFAULT_HOST))
    parser.add_argument("--user", default=os.environ.get("A1_ROBOT_SSH_USER", DEFAULT_USER))
    parser.add_argument("--teleop-file", default=DEFAULT_TELEOP_FILE)
    parser.add_argument("--interface", default=DEFAULT_INTERFACE)
    parser.add_argument("--no-proxy", action="store_true", help="Do not bind SSH to a specific interface")
    parser.add_argument("--proxy", default=DEFAULT_PROXY)
    parser.add_argument("--identity-file")
    parser.add_argument("--connect-timeout", default=5, type=int)
    parser.add_argument("--ssh-timeout", default=5.0, type=float)
    parser.add_argument("--vx", default=0.0, type=float)
    parser.add_argument("--vy", default=0.0, type=float)
    parser.add_argument("--wz", default=0.0, type=float)
    parser.add_argument("--zero", action="store_true", help="Send zero command")
    parser.add_argument("--interactive", "-i", action="store_true")
    parser.add_argument("--step-vx", default=0.05, type=float)
    parser.add_argument("--step-vy", default=0.04, type=float)
    parser.add_argument("--step-wz", default=0.10, type=float)
    parser.add_argument("--heartbeat", default=0.25, type=float)
    parser.add_argument("--zero-on-exit", action="store_true", default=True)
    parser.add_argument("--keep-on-exit", dest="zero_on_exit", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.no_proxy:
        args.interface = ""
    if args.heartbeat <= 0.0 or args.heartbeat > 2.0:
        parser.error("--heartbeat must be in (0, 2]")
    return args


def main():
    args = parse_args()
    try:
        if args.interactive:
            return interactive_loop(args)
        if args.zero:
            send_command(args, 0.0, 0.0, 0.0)
        else:
            send_command(args, args.vx, args.vy, args.wz)
        return 0
    except Exception as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
