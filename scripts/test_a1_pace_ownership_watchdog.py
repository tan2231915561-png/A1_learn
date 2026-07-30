#!/usr/bin/env python3
"""Offline tests for the A1 PACE ownership heartbeat watchdog."""

from __future__ import annotations

from dataclasses import dataclass
import os
import importlib.util
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest


SCRIPT_DIR = Path(__file__).resolve().parent
WATCHDOG_PATH = SCRIPT_DIR / "a1_pace_ownership_watchdog.py"
OWNERSHIP_PREFLIGHT_PATH = SCRIPT_DIR / "03_check_real_ownership.py"


def load_watchdog():
    spec = importlib.util.spec_from_file_location(
        "a1_pace_ownership_watchdog_test_module", WATCHDOG_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load ownership watchdog")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_preflight_without_module_registration():
    spec = importlib.util.spec_from_file_location(
        "a1_pace_ownership_preflight_unregistered_test_module",
        OWNERSHIP_PREFLIGHT_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load ownership preflight")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class FakeCheck:
    passed: bool
    detail: str = ""


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeProcess:
    def __init__(self, returncodes: list[int | None], pid: int = 1234) -> None:
        self.returncodes = list(returncodes)
        self.pid = pid
        self.poll_calls = 0

    def poll(self) -> int | None:
        self.poll_calls += 1
        if self.returncodes:
            return self.returncodes.pop(0)
        return None


class OwnershipWatchdogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.watchdog = load_watchdog()
        self.collector = (Path.cwd() / "a1_pace_collect_real").resolve()
        self.output_dir = (Path.cwd() / "a1-pace-watchdog-output").resolve()

    @staticmethod
    def inline_worker(work: object) -> None:
        if not callable(work):
            raise AssertionError("watchdog worker must be callable")
        work()

    def test_preflight_loads_without_sys_modules_registration(self) -> None:
        preflight = load_preflight_without_module_registration()

        result = preflight.OwnershipCheck((), ())

        self.assertTrue(result.passed)
        self.assertEqual(result.detail, "exclusive A1 low-level ownership")

    def test_default_collector_hasher_reads_current_executable(self) -> None:
        digest = self.watchdog.hash_collector_executable(os.getpid())
        self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_preflight_excludes_only_its_exact_local_pid(self) -> None:
        preflight = load_preflight_without_module_registration()
        own_sender = "401 operator /opt/a1_pace_collect_real --execute"
        other_sender = "402 operator /opt/a1_pace_collect_real --execute"

        own_only = preflight.check_exclusive_ownership(
            local_reader=lambda: own_sender,
            remote_reader=lambda: "",
            excluded_local_pids=(401,),
        )
        second_sender = preflight.check_exclusive_ownership(
            local_reader=lambda: "\n".join((own_sender, other_sender)),
            remote_reader=lambda: "",
            excluded_local_pids=(401,),
        )
        remote_owner = preflight.check_exclusive_ownership(
            local_reader=lambda: own_sender,
            remote_reader=lambda: "501 unitree /home/unitree/A1_sport",
            excluded_local_pids=(401,),
        )

        self.assertTrue(own_only.passed)
        self.assertFalse(second_sender.passed)
        self.assertEqual(second_sender.local_competing_senders, (other_sender,))
        self.assertFalse(remote_owner.passed)
        self.assertEqual(
            remote_owner.remote_active_owners,
            ("501 unitree /home/unitree/A1_sport",),
        )

    def test_default_checker_forwards_pid_exclusion_by_keyword(self) -> None:
        calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        def fake_check_exclusive_ownership(
            *arguments: object, **keywords: object
        ) -> FakeCheck:
            calls.append((arguments, keywords))
            return FakeCheck(True)

        self.watchdog._OWNERSHIP_PREFLIGHT = SimpleNamespace(
            check_exclusive_ownership=fake_check_exclusive_ownership
        )

        result = self.watchdog.default_checker((1234,))

        self.assertTrue(result.passed)
        self.assertEqual(
            calls,
            [((), {"excluded_local_pids": (1234,)})],
        )

    def test_starts_only_after_pass_and_uses_fixed_collector_command(self) -> None:
        checks = iter((FakeCheck(True), FakeCheck(True)))
        checker_arguments: list[tuple[int, ...]] = []
        clock = FakeClock()
        pipe = (41, 42)
        written: list[bytes] = []
        closed: list[int] = []
        launched: list[tuple[list[str], int]] = []
        process = FakeProcess([None, 0])

        result = self.watchdog.run_watchdog(
            collector=self.collector,
            output_dir=self.output_dir,
            checker=lambda excluded_local_pids: (
                checker_arguments.append(excluded_local_pids) or next(checks)
            ),
            process_factory=lambda command, read_fd: (
                launched.append((command, read_fd)) or process
            ),
            pipe_factory=lambda: pipe,
            write_fd=lambda fd, payload: written.append(payload) or len(payload),
            close_fd=closed.append,
            clock=clock,
            sleeper=clock.sleep,
            post_launch_worker_starter=self.inline_worker,
        )

        self.assertEqual(result.stop_reason, "collector_exit")
        self.assertEqual(result.child_returncode, 0)
        self.assertEqual(
            launched,
            [(
                [
                    str(self.collector),
                    "--execute",
                    "--confirm",
                    "A1_PACE_COLLECT",
                    "--monitor-fd",
                    "41",
                    "--output-dir",
                    str(self.output_dir),
                    "--reserved-output-dir",
                ],
                41,
            )],
        )
        self.assertEqual(written, [b"W", b"H", b"F"])
        self.assertEqual(closed, [41, 42])
        self.assertEqual(checker_arguments, [(), (1234,)])
        self.assertLessEqual(max(clock.sleeps, default=0.0), 0.1)

    def test_post_launch_blocked_faults_before_initial_heartbeat(self) -> None:
        checks = iter((FakeCheck(True), FakeCheck(False, "local competitor")))
        checker_arguments: list[tuple[int, ...]] = []
        clock = FakeClock()
        written: list[bytes] = []
        closed: list[int] = []
        process = FakeProcess([None] * 8)

        result = self.watchdog.run_watchdog(
            collector=self.collector,
            output_dir=self.output_dir,
            checker=lambda excluded_local_pids: (
                checker_arguments.append(excluded_local_pids) or next(checks)
            ),
            process_factory=lambda _command, _read_fd: process,
            pipe_factory=lambda: (46, 47),
            write_fd=lambda _fd, payload: written.append(payload) or len(payload),
            close_fd=closed.append,
            clock=clock,
            sleeper=clock.sleep,
            post_launch_worker_starter=self.inline_worker,
        )

        self.assertEqual(result.stop_reason, "post_launch_ownership_blocked")
        self.assertIsNone(result.child_returncode)
        self.assertEqual(written, [b"W", b"F"])
        self.assertEqual(closed, [46, 47])
        self.assertEqual(checker_arguments, [(), (1234,)])
        self.assertEqual(process.poll_calls, 0)

    def test_competitor_after_start_faults_and_closes_without_extra_heartbeat(self) -> None:
        checks = iter(
            (
                FakeCheck(True),
                FakeCheck(True),
                FakeCheck(False, "local competitor"),
            )
        )
        checker_arguments: list[tuple[int, ...]] = []
        clock = FakeClock()
        written: list[bytes] = []
        closed: list[int] = []
        process = FakeProcess([None] * 8)

        result = self.watchdog.run_watchdog(
            collector=self.collector,
            output_dir=self.output_dir,
            checker=lambda excluded_local_pids: (
                checker_arguments.append(excluded_local_pids) or next(checks)
            ),
            process_factory=lambda _command, _read_fd: process,
            pipe_factory=lambda: (51, 52),
            write_fd=lambda _fd, payload: written.append(payload) or len(payload),
            close_fd=closed.append,
            clock=clock,
            sleeper=clock.sleep,
            post_launch_worker_starter=self.inline_worker,
        )

        self.assertEqual(result.stop_reason, "ownership_blocked")
        self.assertIsNone(result.child_returncode)
        self.assertEqual(written, [b"W", b"H", b"H", b"H", b"F"])
        self.assertEqual(closed, [51, 52])
        self.assertEqual(process.poll_calls, 5)
        self.assertEqual(checker_arguments, [(), (1234,), (1234,)])

    def test_post_launch_inventory_error_faults_before_initial_heartbeat(self) -> None:
        checker_arguments: list[tuple[int, ...]] = []
        clock = FakeClock()
        written: list[bytes] = []
        closed: list[int] = []

        def checker(excluded_local_pids: tuple[int, ...]) -> FakeCheck:
            checker_arguments.append(excluded_local_pids)
            if len(checker_arguments) == 1:
                return FakeCheck(True)
            raise RuntimeError("remote inventory unavailable")

        result = self.watchdog.run_watchdog(
            collector=self.collector,
            output_dir=self.output_dir,
            checker=checker,
            process_factory=lambda _command, _read_fd: FakeProcess([None] * 8),
            pipe_factory=lambda: (61, 62),
            write_fd=lambda _fd, payload: written.append(payload) or len(payload),
            close_fd=closed.append,
            clock=clock,
            sleeper=clock.sleep,
            post_launch_worker_starter=self.inline_worker,
        )

        self.assertEqual(result.stop_reason, "post_launch_ownership_inventory_error")
        self.assertEqual(written, [b"W", b"F"])
        self.assertEqual(closed, [61, 62])
        self.assertEqual(checker_arguments, [(), (1234,)])

    def test_initial_inventory_failure_never_launches_collector(self) -> None:
        launched = False
        written: list[bytes] = []
        closed: list[int] = []

        def launch(_command: list[str], _read_fd: int) -> FakeProcess:
            nonlocal launched
            launched = True
            return FakeProcess([0])

        result = self.watchdog.run_watchdog(
            collector=self.collector,
            output_dir=self.output_dir,
            checker=lambda _excluded_local_pids: (
                _ for _ in ()
            ).throw(RuntimeError("ssh failed")),
            process_factory=launch,
            pipe_factory=lambda: (71, 72),
            write_fd=lambda _fd, payload: written.append(payload) or len(payload),
            close_fd=closed.append,
            clock=FakeClock(),
            sleeper=lambda _seconds: None,
            post_launch_worker_starter=self.inline_worker,
        )

        self.assertFalse(launched)
        self.assertEqual(result.stop_reason, "initial_ownership_inventory_error")
        self.assertEqual(written, [b"F"])
        self.assertEqual(closed, [71, 72])

    def test_rejects_unbounded_cadence_before_creating_pipe(self) -> None:
        with self.assertRaisesRegex(self.watchdog.WatchdogError, "check_hz"):
            self.watchdog.run_watchdog(
                collector=self.collector,
                output_dir=self.output_dir,
                checker=lambda _excluded_local_pids: FakeCheck(True),
                check_hz=4.1,
                pipe_factory=lambda: self.fail("pipe must not be created"),
            )

        with self.assertRaisesRegex(self.watchdog.WatchdogError, "heartbeat_hz"):
            self.watchdog.run_watchdog(
                collector=self.collector,
                output_dir=self.output_dir,
                checker=lambda _excluded_local_pids: FakeCheck(True),
                heartbeat_hz=10.1,
                pipe_factory=lambda: self.fail("pipe must not be created"),
            )

    def test_invalid_collector_pid_faults_before_any_heartbeat(self) -> None:
        checker_arguments: list[tuple[int, ...]] = []
        written: list[bytes] = []
        closed: list[int] = []

        result = self.watchdog.run_watchdog(
            collector=self.collector,
            output_dir=self.output_dir,
            checker=lambda excluded_local_pids: (
                checker_arguments.append(excluded_local_pids) or FakeCheck(True)
            ),
            process_factory=lambda _command, _read_fd: FakeProcess([None], pid=0),
            pipe_factory=lambda: (81, 82),
            write_fd=lambda _fd, payload: written.append(payload) or len(payload),
            close_fd=closed.append,
            clock=FakeClock(),
            sleeper=lambda _seconds: None,
            post_launch_worker_starter=self.inline_worker,
        )

        self.assertEqual(result.stop_reason, "collector_pid_error")
        self.assertEqual(checker_arguments, [()])
        self.assertEqual(written, [b"F"])
        self.assertEqual(closed, [81, 82])

    def test_delayed_post_launch_check_sends_w_before_h(self) -> None:
        check_started = threading.Event()
        release_check = threading.Event()
        written: list[bytes] = []
        closed: list[int] = []
        process = FakeProcess([None] * 8 + [0])
        clock = FakeClock()
        released = False

        def checker(excluded_local_pids: tuple[int, ...]) -> FakeCheck:
            if not excluded_local_pids:
                return FakeCheck(True)
            check_started.set()
            if not release_check.wait(timeout=1.0):
                raise RuntimeError("delayed checker was not released")
            return FakeCheck(True)

        def sleeper(seconds: float) -> None:
            nonlocal released
            clock.sleep(seconds)
            if not released:
                self.assertTrue(check_started.wait(timeout=1.0))
                self.assertEqual(written, [b"W"])
                release_check.set()
                released = True
            else:
                threading.Event().wait(timeout=0.001)

        result = self.watchdog.run_watchdog(
            collector=self.collector,
            output_dir=self.output_dir,
            checker=checker,
            process_factory=lambda _command, _read_fd: process,
            pipe_factory=lambda: (91, 92),
            write_fd=lambda _fd, payload: written.append(payload) or len(payload),
            close_fd=closed.append,
            clock=clock,
            sleeper=sleeper,
        )

        self.assertEqual(result.stop_reason, "collector_exit")
        self.assertEqual(written[0], b"W")
        self.assertIn(b"H", written)
        self.assertLess(written.index(b"W"), written.index(b"H"))
        self.assertEqual(closed, [91, 92])

    def test_heartbeat_rate_remains_capped_after_post_launch_pass(self) -> None:
        clock = FakeClock()
        written: list[tuple[float, bytes]] = []
        process = FakeProcess([None] * 6 + [0])

        result = self.watchdog.run_watchdog(
            collector=self.collector,
            output_dir=self.output_dir,
            checker=lambda _excluded_local_pids: FakeCheck(True),
            process_factory=lambda _command, _read_fd: process,
            pipe_factory=lambda: (101, 102),
            write_fd=lambda _fd, payload: (
                written.append((clock.now, payload)) or len(payload)
            ),
            close_fd=lambda _fd: None,
            clock=clock,
            sleeper=clock.sleep,
            post_launch_worker_starter=self.inline_worker,
        )

        self.assertEqual(result.stop_reason, "collector_exit")
        heartbeat_times = [
            sent_at for sent_at, payload in written if payload == b"H"
        ]
        self.assertGreaterEqual(len(heartbeat_times), 2)
        self.assertTrue(all(
            later - earlier >= 0.1 - 1e-9
            for earlier, later in zip(heartbeat_times, heartbeat_times[1:])
        ))

    def test_command_record_contains_actual_argv_and_pid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            record = (Path(directory) / "command.json").resolve()
            process = FakeProcess([None, 0], pid=4321)
            result = self.watchdog.run_watchdog(
                collector=self.collector, output_dir=self.output_dir,
                checker=lambda _pids: FakeCheck(True),
                process_factory=lambda _argv, _fd: process, pipe_factory=lambda: (111, 112),
                write_fd=lambda _fd, payload: len(payload), close_fd=lambda _fd: None,
                clock=FakeClock(), sleeper=lambda _seconds: None,
                post_launch_worker_starter=self.inline_worker, command_record_path=record,
                collector_hasher=lambda _pid: "a" * 64,
            )
            self.assertEqual(result.stop_reason, "collector_exit")
            document = __import__("json").loads(record.read_text(encoding="ascii"))
            self.assertEqual(document["collector_pid"], 4321)
            self.assertEqual(document["collector_sha256"], "a" * 64)
            self.assertEqual(document["argv"], [str(self.collector), "--execute", "--confirm", "A1_PACE_COLLECT", "--monitor-fd", "111", "--output-dir", str(self.output_dir), "--reserved-output-dir"])

    def test_bootstrap_heartbeat_precedes_command_record_work(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            record = (Path(directory) / "command.json").resolve()
            written: list[bytes] = []
            observed_before_record: list[list[bytes]] = []
            result = self.watchdog.run_watchdog(
                collector=self.collector, output_dir=self.output_dir,
                checker=lambda _pids: FakeCheck(True),
                process_factory=lambda _argv, _fd: FakeProcess([None, 0]),
                pipe_factory=lambda: (116, 117),
                write_fd=lambda _fd, payload: written.append(payload) or len(payload),
                close_fd=lambda _fd: None, clock=FakeClock(), sleeper=lambda _seconds: None,
                post_launch_worker_starter=self.inline_worker, command_record_path=record,
                collector_hasher=lambda _pid: "b" * 64,
                command_recorder=lambda _path, _argv, _pid, _sha: (
                    observed_before_record.append(list(written))
                ),
            )
            self.assertEqual(result.stop_reason, "collector_exit")
            self.assertEqual(observed_before_record, [[b"W"]])
            self.assertEqual(written, [b"W", b"H", b"F"])

    def test_existing_command_record_rejects_before_launch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            record = (Path(directory) / "command.json").resolve()
            record.write_text("existing", encoding="ascii")
            launched = False
            def launch(_argv: list[str], _fd: int) -> FakeProcess:
                nonlocal launched
                launched = True
                return FakeProcess([0])
            with self.assertRaisesRegex(self.watchdog.WatchdogError, "command record"):
                self.watchdog.run_watchdog(collector=self.collector, output_dir=self.output_dir,
                    checker=lambda _pids: FakeCheck(True), process_factory=launch,
                command_record_path=record, pipe_factory=lambda: self.fail("pipe"))
            self.assertFalse(launched)

    def test_command_record_symlink_ancestor_rejects_before_launch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real_parent = root / "real-parent"
            nested = real_parent / "nested"
            nested.mkdir(parents=True)
            linked_parent = root / "linked-parent"
            try:
                linked_parent.symlink_to(real_parent, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is unavailable")
            launched = False

            def launch(_argv: list[str], _fd: int) -> FakeProcess:
                nonlocal launched
                launched = True
                return FakeProcess([0])

            with self.assertRaisesRegex(self.watchdog.WatchdogError, "symlink"):
                self.watchdog.run_watchdog(
                    collector=self.collector,
                    output_dir=self.output_dir,
                    checker=lambda _pids: FakeCheck(True),
                    process_factory=launch,
                    command_record_path=linked_parent / "nested" / "command.json",
                    pipe_factory=lambda: self.fail("pipe"),
                )
            self.assertFalse(launched)

    def test_command_record_failure_keeps_bootstrap_alive_but_prevents_h(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            written: list[bytes] = []
            closed: list[int] = []
            result = self.watchdog.run_watchdog(
            collector=self.collector, output_dir=self.output_dir,
            checker=lambda _pids: FakeCheck(True), process_factory=lambda _argv, _fd: FakeProcess([None]),
            pipe_factory=lambda: (121, 122), write_fd=lambda _fd, payload: written.append(payload) or len(payload),
            close_fd=closed.append, clock=FakeClock(), sleeper=lambda _seconds: None,
            post_launch_worker_starter=self.inline_worker, command_record_path=(Path(directory) / "record.json").resolve(),
            command_recorder=lambda _path, _argv, _pid, _sha: (_ for _ in ()).throw(RuntimeError("record failed")),
            )
            self.assertEqual(result.stop_reason, "command_record_error")
            self.assertEqual(written, [b"W", b"F"])
            self.assertNotIn(b"H", written)
            self.assertEqual(closed, [121, 122])

    def test_collector_hash_failure_keeps_bootstrap_alive_but_prevents_h(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            written: list[bytes] = []
            result = self.watchdog.run_watchdog(
                collector=self.collector, output_dir=self.output_dir,
                checker=lambda _pids: FakeCheck(True),
                process_factory=lambda _argv, _fd: FakeProcess([None]), pipe_factory=lambda: (131, 132),
                write_fd=lambda _fd, payload: written.append(payload) or len(payload), close_fd=lambda _fd: None,
                clock=FakeClock(), sleeper=lambda _seconds: None,
                post_launch_worker_starter=self.inline_worker,
                command_record_path=(Path(directory) / "record.json").resolve(),
                collector_hasher=lambda _pid: (_ for _ in ()).throw(RuntimeError("hash failed")),
            )
            self.assertEqual(result.stop_reason, "command_record_error")
            self.assertEqual(written, [b"W", b"F"])
            self.assertNotIn(b"H", written)


if __name__ == "__main__":
    unittest.main()
