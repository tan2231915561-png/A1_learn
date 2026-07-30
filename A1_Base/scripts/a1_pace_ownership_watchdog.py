#!/usr/bin/env python3
"""External fail-closed ownership heartbeat for a physical A1 PACE collection.

The collector only receives one inherited pipe descriptor.  It never starts
SSH, a process inventory, or a network probe inside its real-time loop; this
process performs the comparatively slow ownership checks outside that loop.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import errno
import importlib.util
import math
import os
import json
import hashlib
import stat
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import ModuleType
from typing import Callable, Protocol, Sequence


DEFAULT_CHECK_HZ = 4.0
DEFAULT_HEARTBEAT_HZ = 10.0
MAX_CHECK_HZ = 4.0
MAX_HEARTBEAT_HZ = 10.0
HEARTBEAT = b"H"
BOOTSTRAP_HEARTBEAT = b"W"
FAULT = b"F"
CONFIRMATION = "A1_PACE_COLLECT"
_OWNERSHIP_PREFLIGHT: ModuleType | None = None


class WatchdogError(RuntimeError):
    """The watchdog cannot safely maintain the collector heartbeat."""


class OwnershipResult(Protocol):
    """The minimal read-only result exported by the ownership preflight."""

    @property
    def passed(self) -> bool:
        """Whether fresh local and remote ownership inventories are clear."""

    @property
    def detail(self) -> str:
        """Human-readable reason for a blocked inventory."""


class ChildProcess(Protocol):
    @property
    def pid(self) -> int:
        """Return the positive OS PID assigned to the collector."""

    def poll(self) -> int | None:
        """Return an exit code when the collector has exited."""


Checker = Callable[[tuple[int, ...]], OwnershipResult]
ProcessFactory = Callable[[list[str], int], ChildProcess]
PipeFactory = Callable[[], tuple[int, int]]
FdWriter = Callable[[int, bytes], int]
FdCloser = Callable[[int], None]
Clock = Callable[[], float]
Sleeper = Callable[[float], None]
WorkerStarter = Callable[[Callable[[], None]], None]
CommandRecorder = Callable[[Path, list[str], int, str], None]
CollectorHasher = Callable[[int], str]


@dataclass(frozen=True)
class WatchdogResult:
    """Reason the watchdog stopped forwarding heartbeats."""

    stop_reason: str
    child_returncode: int | None
    detail: str = ""


def _load_ownership_preflight() -> ModuleType:
    global _OWNERSHIP_PREFLIGHT
    if _OWNERSHIP_PREFLIGHT is not None:
        return _OWNERSHIP_PREFLIGHT

    source = Path(__file__).with_name("03_check_real_ownership.py")
    spec = importlib.util.spec_from_file_location(
        "a1_pace_ownership_preflight", source
    )
    if spec is None or spec.loader is None:
        raise WatchdogError(f"cannot load ownership preflight: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _OWNERSHIP_PREFLIGHT = module
    return _OWNERSHIP_PREFLIGHT


def default_checker(excluded_local_pids: tuple[int, ...] = ()) -> OwnershipResult:
    """Run the established read-only ownership check once."""

    ownership = _load_ownership_preflight()
    checker = getattr(ownership, "check_exclusive_ownership", None)
    if not callable(checker):
        raise WatchdogError("ownership preflight has no reusable checker")
    return checker(excluded_local_pids=excluded_local_pids)


def default_process_factory(command: list[str], read_fd: int) -> ChildProcess:
    """Launch the collector with only its read end inherited."""

    if os.name != "posix":
        raise WatchdogError("ownership watchdog requires a POSIX pipe")
    return subprocess.Popen(
        command,
        close_fds=True,
        pass_fds=(read_fd,),
        stdin=subprocess.DEVNULL,
    )


def _validate_rate(name: str, value: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WatchdogError(f"{name} must be a finite positive number")
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0.0 or rate > maximum:
        raise WatchdogError(f"{name} must be in (0, {maximum}]")
    return rate


def _validate_paths(collector: Path, output_dir: Path) -> tuple[Path, Path]:
    if not collector.is_absolute():
        raise WatchdogError("collector path must be absolute")
    if not output_dir.is_absolute():
        raise WatchdogError("output directory must be absolute")
    return collector, output_dir


def _is_clear(result: OwnershipResult) -> tuple[bool, str]:
    try:
        passed = result.passed
        detail = result.detail
    except AttributeError as error:
        raise WatchdogError("ownership checker returned an invalid result") from error
    if type(passed) is not bool or not isinstance(detail, str):
        raise WatchdogError("ownership checker returned an invalid result")
    return passed, detail


def _send(write_fd: int, payload: bytes, writer: FdWriter) -> bool:
    try:
        return writer(write_fd, payload) == len(payload)
    except Exception:
        return False


def _collector_pid(child: ChildProcess) -> int:
    try:
        pid = child.pid
    except Exception as error:
        raise WatchdogError("collector process did not provide a PID") from error
    if type(pid) is not int or pid <= 0:
        raise WatchdogError("collector process did not provide a positive PID")
    return pid


def _start_daemon_worker(work: Callable[[], None]) -> None:
    worker = threading.Thread(target=work, daemon=True)
    worker.start()


def _validate_command_record_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    if not path.is_absolute() or not path.name:
        raise WatchdogError("command record path must be an absent file in an existing absolute directory")
    directory_fd = _open_no_symlink_directory(path.parent, "command record parent")
    try:
        try:
            os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        except OSError as error:
            raise WatchdogError(
                f"cannot inspect command record path: {error}"
            ) from error
        else:
            raise WatchdogError(
                "command record path must be an absent file in an existing absolute directory"
            )
    finally:
        os.close(directory_fd)
    return path


def _open_no_symlink_directory(path: Path, label: str) -> int:
    if not path.is_absolute() or any(
        component in {"", ".", ".."} for component in path.parts[1:]
    ):
        raise WatchdogError(f"{label} must be an absolute canonical directory")
    nofollow = getattr(os, "O_NOFOLLOW", None)
    directory = getattr(os, "O_DIRECTORY", None)
    if nofollow is None or directory is None:
        raise WatchdogError("O_NOFOLLOW and O_DIRECTORY are required")
    flags = os.O_RDONLY | nofollow | directory | getattr(os, "O_CLOEXEC", 0)
    descriptor = -1
    try:
        descriptor = os.open("/", flags)
        for component in path.parts[1:]:
            component_info = os.stat(
                component, dir_fd=descriptor, follow_symlinks=False
            )
            if stat.S_ISLNK(component_info.st_mode):
                raise WatchdogError(f"{label} must not contain a symlink")
            if not stat.S_ISDIR(component_info.st_mode):
                raise WatchdogError(
                    f"{label} contains a non-directory component: {component}"
                )
            child_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child_descriptor
        if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise WatchdogError(f"{label} must be a directory")
        return descriptor
    except WatchdogError:
        if descriptor >= 0:
            os.close(descriptor)
        raise
    except OSError as error:
        if descriptor >= 0:
            os.close(descriptor)
        if error.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise WatchdogError(f"{label} must not contain a symlink") from error
        raise WatchdogError(f"cannot open {label}: {error}") from error


def hash_collector_executable(collector_pid: int) -> str:
    # procfs exposes exe as a magic symlink; after the positive child-PID check,
    # open the resolved executable and verify the resulting descriptor is regular.
    descriptor = os.open(f"/proc/{collector_pid}/exe", os.O_RDONLY)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise WatchdogError("collector executable is not a regular file")
        digest = hashlib.sha256()
        while True:
            chunk = os.read(descriptor, 65536)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)
    finally:
        os.close(descriptor)


def write_command_record(path: Path, argv: list[str], collector_pid: int,
                          collector_sha256: str) -> None:
    if len(collector_sha256) != 64 or any(char not in "0123456789abcdef" for char in collector_sha256):
        raise WatchdogError("collector hash must be lowercase SHA-256")
    payload = (json.dumps({"schema_version": "a1_pace_watchdog_command/v1",
                          "collector": argv[0], "argv": argv,
                          "collector_pid": collector_pid, "collector_sha256": collector_sha256},
                         ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise WatchdogError("O_NOFOLLOW is unavailable")
    directory_fd = _open_no_symlink_directory(path.parent, "command record parent")
    descriptor = -1
    try:
        descriptor = os.open(
            path.name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow |
            getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=directory_fd,
        )
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise WatchdogError("cannot fully write command record")
            offset += written
        os.fsync(descriptor)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        os.fsync(directory_fd)
        os.close(directory_fd)


def run_watchdog(
    *,
    collector: Path,
    output_dir: Path,
    checker: Checker = default_checker,
    process_factory: ProcessFactory = default_process_factory,
    pipe_factory: PipeFactory = os.pipe,
    write_fd: FdWriter = os.write,
    close_fd: FdCloser = os.close,
    clock: Clock = time.monotonic,
    sleeper: Sleeper = time.sleep,
    post_launch_worker_starter: WorkerStarter = _start_daemon_worker,
    command_record_path: Path | None = None,
    command_recorder: CommandRecorder = write_command_record,
    collector_hasher: CollectorHasher = hash_collector_executable,
    check_hz: float = DEFAULT_CHECK_HZ,
    heartbeat_hz: float = DEFAULT_HEARTBEAT_HZ,
) -> WatchdogResult:
    """Run an external ownership watchdog until the collector or gate stops.

    A bootstrap W is written immediately after the child PID is validated.
    An H is written only after the post-launch ownership check and optional
    command-record attestation both succeed. Any inventory failure, ownership
    conflict, heartbeat write failure, or child exit writes F where possible
    and closes the pipe so the collector fails safe on its own bounded
    heartbeat timeout.
    """

    collector, output_dir = _validate_paths(Path(collector), Path(output_dir))
    command_record_path = _validate_command_record_path(command_record_path)
    check_rate = _validate_rate("check_hz", check_hz, MAX_CHECK_HZ)
    heartbeat_rate = _validate_rate(
        "heartbeat_hz", heartbeat_hz, MAX_HEARTBEAT_HZ
    )
    check_period = 1.0 / check_rate
    heartbeat_period = 1.0 / heartbeat_rate

    try:
        read_fd, write_fd_number = pipe_factory()
    except OSError as error:
        raise WatchdogError(f"cannot create ownership pipe: {error}") from error
    if (
        type(read_fd) is not int
        or type(write_fd_number) is not int
        or read_fd < 0
        or write_fd_number < 0
        or read_fd == write_fd_number
    ):
        raise WatchdogError("ownership pipe factory returned invalid descriptors")
    read_open = True
    write_open = True

    def close_read() -> None:
        nonlocal read_open
        if read_open:
            read_open = False
            try:
                close_fd(read_fd)
            except OSError:
                pass

    def close_write() -> None:
        nonlocal write_open
        if write_open:
            write_open = False
            try:
                close_fd(write_fd_number)
            except OSError:
                pass

    def fail(stop_reason: str, detail: str, child_returncode: int | None = None) -> WatchdogResult:
        if write_open:
            _send(write_fd_number, FAULT, write_fd)
        close_read()
        close_write()
        return WatchdogResult(stop_reason, child_returncode, detail)

    try:
        try:
            initial_result = checker(())
            initial_passed, initial_detail = _is_clear(initial_result)
        except Exception as error:
            return fail("initial_ownership_inventory_error", str(error))
        if not initial_passed:
            return fail("initial_ownership_blocked", initial_detail)

        command = [
            str(collector),
            "--execute",
            "--confirm",
            CONFIRMATION,
            "--monitor-fd",
            str(read_fd),
            "--output-dir",
            str(output_dir),
            "--reserved-output-dir",
        ]
        try:
            child = process_factory(command, read_fd)
        except Exception as error:
            return fail("collector_launch_error", str(error))
        close_read()

        try:
            child_pid = _collector_pid(child)
        except Exception as error:
            return fail("collector_pid_error", str(error))

        def poll_collector() -> WatchdogResult | None:
            try:
                child_returncode = child.poll()
            except Exception as error:
                return fail("collector_poll_error", str(error))
            if child_returncode is None:
                return None
            if type(child_returncode) is not int:
                return fail(
                    "collector_poll_error",
                    "collector poll returned a non-integer status",
                )
            return fail("collector_exit", "collector exited", child_returncode)

        # Keep the inherited gate alive before any slow procfs/hash/fsync work.
        # Only this watchdog thread writes the pipe; the worker just publishes
        # its result through the event below.
        if not _send(write_fd_number, BOOTSTRAP_HEARTBEAT, write_fd):
            return fail(
                "bootstrap_heartbeat_write_error", "cannot write initial W"
            )

        post_launch_done = threading.Event()
        post_launch_result: OwnershipResult | None = None
        post_launch_error: BaseException | None = None
        command_record_error: BaseException | None = None

        def complete_post_launch_attestation() -> None:
            nonlocal post_launch_result, post_launch_error, command_record_error
            try:
                post_launch_result = checker((child_pid,))
            except BaseException as error:
                post_launch_error = error
            else:
                if command_record_path is not None:
                    try:
                        command_recorder(command_record_path, command, child_pid,
                                         collector_hasher(child_pid))
                    except BaseException as error:
                        command_record_error = error
            finally:
                post_launch_done.set()

        try:
            post_launch_worker_starter(complete_post_launch_attestation)
        except Exception as error:
            return fail("post_launch_ownership_inventory_error", str(error))

        try:
            now = clock()
        except Exception as error:
            return fail("watchdog_clock_error", str(error))
        next_bootstrap_heartbeat = now + heartbeat_period
        while not post_launch_done.is_set():
            child_stop = poll_collector()
            if child_stop is not None:
                return child_stop

            try:
                now = clock()
            except Exception as error:
                return fail("watchdog_clock_error", str(error))
            if post_launch_done.is_set():
                break
            if now >= next_bootstrap_heartbeat:
                if not _send(write_fd_number, BOOTSTRAP_HEARTBEAT, write_fd):
                    return fail(
                        "bootstrap_heartbeat_write_error",
                        "cannot write bootstrap W",
                    )
                next_bootstrap_heartbeat = now + heartbeat_period

            try:
                now = clock()
            except Exception as error:
                return fail("watchdog_clock_error", str(error))
            try:
                sleeper(max(0.0, next_bootstrap_heartbeat - now))
            except Exception as error:
                return fail("watchdog_sleep_error", str(error))

        if post_launch_error is not None:
            return fail(
                "post_launch_ownership_inventory_error", str(post_launch_error)
            )
        if command_record_error is not None:
            return fail("command_record_error", str(command_record_error))
        try:
            post_launch_passed, post_launch_detail = _is_clear(post_launch_result)
        except Exception as error:
            return fail("post_launch_ownership_inventory_error", str(error))
        if not post_launch_passed:
            return fail("post_launch_ownership_blocked", post_launch_detail)

        child_stop = poll_collector()
        if child_stop is not None:
            return child_stop
        if not _send(write_fd_number, HEARTBEAT, write_fd):
            return fail("initial_heartbeat_write_error", "cannot write initial H")

        try:
            now = clock()
        except Exception as error:
            return fail("watchdog_clock_error", str(error))
        next_check = now + check_period
        next_heartbeat = now + heartbeat_period
        while True:
            child_stop = poll_collector()
            if child_stop is not None:
                return child_stop

            try:
                now = clock()
            except Exception as error:
                return fail("watchdog_clock_error", str(error))
            if now >= next_check:
                try:
                    result = checker((child_pid,))
                    passed, detail = _is_clear(result)
                except Exception as error:
                    return fail("ownership_inventory_error", str(error))
                if not passed:
                    return fail("ownership_blocked", detail)
                next_check = now + check_period

            if now >= next_heartbeat:
                if not _send(write_fd_number, HEARTBEAT, write_fd):
                    return fail("heartbeat_write_error", "cannot write H")
                next_heartbeat = now + heartbeat_period

            try:
                now = clock()
            except Exception as error:
                return fail("watchdog_clock_error", str(error))
            delay = min(next_check, next_heartbeat) - now
            try:
                sleeper(max(0.0, delay))
            except Exception as error:
                return fail("watchdog_sleep_error", str(error))
    finally:
        close_read()
        close_write()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the external fail-closed A1 PACE ownership watchdog."
    )
    parser.add_argument("--collector", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--check-hz", type=float, default=DEFAULT_CHECK_HZ)
    parser.add_argument("--heartbeat-hz", type=float, default=DEFAULT_HEARTBEAT_HZ)
    parser.add_argument("--command-record", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_args(argv)
    try:
        result = run_watchdog(
            collector=arguments.collector,
            output_dir=arguments.output_dir,
            check_hz=arguments.check_hz,
            heartbeat_hz=arguments.heartbeat_hz,
            command_record_path=arguments.command_record,
        )
    except WatchdogError as error:
        print(f"BLOCK A1 PACE ownership watchdog: {error}", file=sys.stderr)
        return 2

    if result.stop_reason == "collector_exit" and result.child_returncode == 0:
        print("PASS A1 PACE ownership watchdog")
        return 0
    print(
        f"BLOCK A1 PACE ownership watchdog: {result.stop_reason}: {result.detail}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
