#!/usr/bin/env python3
"""ProxyCommand helper that binds an SSH TCP connection to a network interface."""

from __future__ import annotations

import os
import socket
import sys
import threading


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: ssh_bind_interface_proxy.py <ifname> <host> <port>", file=sys.stderr)
        return 2

    ifname, host, raw_port = sys.argv[1:]
    port = int(raw_port)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, ifname.encode() + b"\0")
    sock.connect((host, port))

    stdin_fd = sys.stdin.buffer.fileno()
    stdout_fd = sys.stdout.buffer.fileno()

    def pump_stdin_to_socket() -> None:
        while True:
            data = os.read(stdin_fd, 16384)
            if not data:
                try:
                    sock.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                return
            sock.sendall(data)

    stdin_thread = threading.Thread(target=pump_stdin_to_socket, daemon=True)
    stdin_thread.start()

    while True:
        try:
            data = sock.recv(16384)
        except OSError:
            return 1
        if not data:
            return 0
        os.write(stdout_fd, data)


if __name__ == "__main__":
    raise SystemExit(main())
