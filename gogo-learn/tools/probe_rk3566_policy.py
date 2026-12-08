#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import socket
import statistics
import struct
import time


REQ_MAGIC = 0x474F4751
RESP_MAGIC = 0x474F4752
OBS_DIM = 47
ACTION_DIM = 12
REQ_STRUCT = struct.Struct("<II47f")
RESP_STRUCT = struct.Struct("<IIII12f")


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("server closed the socket")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe the RK3566 TCP policy server.")
    parser.add_argument("--host", default="192.168.11.102")
    parser.add_argument("--port", type=int, default=9090)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--random", action="store_true", help="Send random observations instead of zeros.")
    args = parser.parse_args()

    rng = random.Random(7)
    roundtrip_us = []
    inference_us = []
    checksum = 0

    with socket.create_connection((args.host, args.port), timeout=args.timeout) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(args.timeout)
        for seq in range(args.runs):
            if args.random:
                obs = [rng.uniform(-1.0, 1.0) for _ in range(OBS_DIM)]
            else:
                obs = [0.0] * OBS_DIM
            start = time.perf_counter_ns()
            sock.sendall(REQ_STRUCT.pack(REQ_MAGIC, seq, *obs))
            packet = recv_exact(sock, RESP_STRUCT.size)
            elapsed_us = (time.perf_counter_ns() - start) / 1000.0
            magic, resp_seq, checksum, inf_us, *actions = RESP_STRUCT.unpack(packet)
            if magic != RESP_MAGIC or resp_seq != seq:
                raise RuntimeError(f"bad response magic=0x{magic:08x} seq={resp_seq} expected={seq}")
            if len(actions) != ACTION_DIM:
                raise RuntimeError(f"bad action dim: {len(actions)}")
            roundtrip_us.append(elapsed_us)
            inference_us.append(inf_us)

    print(
        "RESULT "
        f"host={args.host} port={args.port} runs={args.runs} checksum=0x{checksum:08x} "
        f"roundtrip_avg_us={statistics.fmean(roundtrip_us):.1f} "
        f"roundtrip_p95_us={statistics.quantiles(roundtrip_us, n=20)[18]:.1f} "
        f"inference_avg_us={statistics.fmean(inference_us):.1f} "
        f"inference_p95_us={statistics.quantiles(inference_us, n=20)[18]:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
