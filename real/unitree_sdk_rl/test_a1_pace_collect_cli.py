#!/usr/bin/env python3
"""CLI and capability contract for the offline A1 PACE collector."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


require(
    len(sys.argv) == 13,
    "usage: test_a1_pace_collect_cli.py BINARY SOURCE CMAKE ISOLATION_SCRIPT "
    "DRYRUN_WRAPPER EXECUTE_WRAPPER FINALIZE_WRAPPER BUILD_SCRIPT "
    "OWNERSHIP_PREFLIGHT WATCHDOG PROVENANCE PLAN",
)
binary = Path(sys.argv[1])
source = Path(sys.argv[2])
cmake = Path(sys.argv[3])
isolation_script = Path(sys.argv[4])
dryrun_wrapper = Path(sys.argv[5])
execute_wrapper = Path(sys.argv[6])
finalize_wrapper = Path(sys.argv[7])
build_script = Path(sys.argv[8])
ownership_preflight = Path(sys.argv[9])
watchdog = Path(sys.argv[10])
provenance = Path(sys.argv[11])
plan = Path(sys.argv[12])
require(binary.is_file(), f"missing collector binary: {binary}")
require(source.is_file(), f"missing collector source: {source}")
require(cmake.is_file(), f"missing collector CMake file: {cmake}")
require(isolation_script.is_file(),
        f"missing collector isolation script: {isolation_script}")
require(dryrun_wrapper.is_file(),
        f"missing collector dry-run wrapper: {dryrun_wrapper}")
require(execute_wrapper.is_file(),
        f"missing collector execute wrapper: {execute_wrapper}")
require(finalize_wrapper.is_file(),
        f"missing collector finalization wrapper: {finalize_wrapper}")
require(build_script.is_file(), f"missing SDK build script: {build_script}")
require(ownership_preflight.is_file(),
        f"missing ownership preflight: {ownership_preflight}")
require(watchdog.is_file(), f"missing ownership watchdog: {watchdog}")
require(provenance.is_file(), f"missing provenance builder: {provenance}")
require(plan.is_file(), f"missing implementation plan: {plan}")


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(binary), *args],
        check=False,
        capture_output=True,
        env=os.environ.copy(),
        text=True,
        timeout=15,
    )


UNITREE_JOINT_ORDER = (
    "FR_hip", "FR_thigh", "FR_calf", "FL_hip", "FL_thigh", "FL_calf",
    "RR_hip", "RR_thigh", "RR_calf", "RL_hip", "RL_thigh", "RL_calf",
)
PHYSICAL_FINALIZER_OVERRIDE_NAMES = (
    "A1_PACE_A1_BASE_ROOT",
    "A1_PACE_COLLECTOR_BINARY",
    "ISAACLAB_SH",
    "ISAACLAB_ROOT",
    "A1_PACE_GOGO_ROOT",
    "PACE_REPO_ROOT",
    "UNITREE_LEGGED_SDK_ROOT",
    "A1_PACE_JSONSCHEMA_PATH",
)
GOLDEN_CSV = source.parents[2] / "contracts" / "a1_pace_golden_v1.csv"
require(GOLDEN_CSV.is_file(), f"missing frozen CSV contract: {GOLDEN_CSV}")
CSV_COLUMNS = tuple(GOLDEN_CSV.read_text(encoding="ascii").splitlines()[0].split(","))
require(len(CSV_COLUMNS) == 176, "frozen CSV contract must contain 176 columns")



def expected_state(index: int) -> str:
    if index < 1000:
        return "Baseline"
    if index < 2000:
        return "CenterRamp"
    if index < 3000:
        return "ChirpRampIn"
    if index < 13000:
        return "Chirp"
    if index < 14000:
        return "ChirpRampOut"
    return "NormalDamping"


def float32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_simulation_evidence(
    evidence_dir: Path, *, descriptor: Path, csv_path: Path, robot_serial: str,
) -> None:
    """Create an explicitly simulation-only audit fixture for the no-UDP path."""

    evidence_dir.mkdir()
    descriptor_sha256 = file_digest(descriptor)
    csv_sha256 = file_digest(csv_path)
    approval = evidence_dir / "acceleration-approval.txt"
    approval.write_text("simulation acceleration approval\n", encoding="ascii")
    video = evidence_dir / "fixture-video.bin"
    video.write_bytes(b"simulation audit video\n")

    def common(schema_version: str) -> dict[str, object]:
        return {
            "schema_version": schema_version,
            "status": "PASS",
            "captured_at": "2026-07-20T00:00:00Z",
            "robot_serial": robot_serial,
            "descriptor_sha256": descriptor_sha256,
            "mode": "simulation",
        }

    documents: dict[str, dict[str, object]] = {}
    battery = common("a1_pace_battery_preflight/v1")
    battery.update({"device": "simulation audit meter", "voltage_v": 24.0})
    documents["battery_preflight.json"] = battery

    acceleration = common("a1_pace_acceleration_limit_evidence/v1")
    acceleration.update({
        "units": "rad/s^2",
        "max_abs_ddq_rad_s2": [250.0] * 12,
        "source_kind": "measured_test",
        "source_reference": "simulation audit fixture",
        "source_artifact": approval.name,
        "source_artifact_sha256": file_digest(approval),
        "rationale": "non-physical end-to-end conversion coverage",
        "approved_by": "test",
    })
    documents["acceleration_evidence.json"] = acceleration

    for name, schema in (
        ("fixture_evidence.json", "a1_pace_fixture_evidence/v1"),
        ("e_stop_evidence.json", "a1_pace_emergency_stop_evidence/v1"),
        ("previous_qc.json", "a1_pace_previous_qc/v1"),
    ):
        document = common(schema)
        document.update({"method": "simulation audit fixture", "verified_by": "test"})
        documents[name] = document

    video_marker = common("a1_pace_video_marker/v1")
    video_marker.update({
        "raw_csv_sha256": csv_sha256,
        "source_video": video.name,
        "source_video_sha256": file_digest(video),
        "method": "simulation audit marker",
        "sample_count": 100,
        "translation_median_m": 0.0,
        "translation_mad_m": 0.0,
        "rotation_median_rad": 0.0,
        "rotation_mad_rad": 0.0,
    })
    documents["video_marker.json"] = video_marker

    for name, document in documents.items():
        (evidence_dir / name).write_text(
            json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="ascii",
        )


def create_clean_a1_snapshot(source_root: Path, destination: Path) -> Path:
    """Commit a disposable copy of the current source state for provenance tests."""

    cloned = subprocess.run(
        ["git", "clone", "--no-local", "--quiet", str(source_root), str(destination)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    require(cloned.returncode == 0,
            "cannot create disposable A1 source snapshot: " + cloned.stderr.strip())
    changed = subprocess.run(
        ["git", "-C", str(source_root), "diff", "--name-only", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    require(changed.returncode == 0, "cannot list changed A1 source files")
    untracked = subprocess.run(
        ["git", "-C", str(source_root), "ls-files", "--others", "--exclude-standard"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    require(untracked.returncode == 0, "cannot list untracked A1 source files")
    paths = set(changed.stdout.splitlines()) | set(untracked.stdout.splitlines())
    for relative_text in sorted(path for path in paths if not path.startswith("Testing/")):
        relative = Path(relative_text)
        source_path = source_root / relative
        destination_path = destination / relative
        if source_path.exists():
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination_path)
        else:
            destination_path.unlink(missing_ok=True)
    for arguments in (
        ("config", "user.email", "a1-pace-test@example.invalid"),
        ("config", "user.name", "A1 PACE Test"),
        ("add", "--all"),
        (
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "test: snapshot current A1 PACE source",
        ),
    ):
        completed = subprocess.run(
            ["git", "-C", str(destination), *arguments],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        require(completed.returncode == 0,
                "cannot commit disposable A1 source snapshot: " + completed.stderr.strip())
    return destination


help_result = run("--help")
require(help_result.returncode == 0, "--help did not exit successfully")
require("--simulate --output-dir ABSOLUTE_PATH" in help_result.stdout,
        "help omits the fixed simulation interface")
require("--execute --confirm A1_PACE_COLLECT --output-dir ABSOLUTE_PATH" in
        help_result.stdout, "help omits the confirmed execute interface")
require("--monitor-fd FD" in help_result.stdout,
        "help omits the execute ownership-monitor interface")
for forbidden_help in ("--kp", "--frequency"):
    require(forbidden_help not in help_result.stdout,
            f"help exposes unsupported capability: {forbidden_help}")
require(help_result.stderr == "", "--help wrote to stderr")

with tempfile.TemporaryDirectory(prefix="a1_pace_describe.") as parent_text:
    parent = Path(parent_text)
    absent = Path(parent_text) / "must_not_exist"
    described = run("--describe-trial")
    require(described.returncode == 0, f"describe failed: {described.stderr}")
    require(described.stderr == "", "describe wrote to stderr")
    require(not absent.exists(), "describe created an output directory")
    description = json.loads(described.stdout)
    require(description["schema_version"] == "a1_pace_trial_descriptor/v1" and
            description["dt_s"] == 0.002 and description["sample_count"] == 15000 and
            description["fit_window"] == {"start": 3000, "end": 13000, "count": 10000},
            "describe schema mismatch")
    require(description["schedule_cycles"] == {
        "Baseline": 1000, "CenterRamp": 1000, "ChirpRampIn": 1000,
        "Chirp": 10000, "ChirpRampOut": 1000, "NormalDamping": 1000,
    }, "describe schedule mismatch")
    require(description["chirp"] == {
        "dt_s": 0.002, "duration_s": 20.0, "f0_hz": 0.1, "f1_hz": 10.0,
        "center_rad": [0.0, 0.8, -1.5] * 4,
        "amplitude_rad": [0.06] * 12,
        "direction": [-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "phase_rad": [0.0] * 12,
    }, "describe chirp mismatch")
    require(description["limits"] == {
        "q_lower": [-0.8028514559173916, -1.0471975511965976, -2.6965336943312392] * 4,
        "q_upper": [0.8028514559173916, 4.1887902047863905, -0.9162978572970231] * 4,
        "max_abs_velocity": [20.0] * 12,
        "max_abs_acceleration": [250.0] * 12,
    }, "describe limits mismatch")
    require(description["control"] == {"kp": 25.0, "kd": 0.5} and
            description["damping"] == {"q_des": 2146000000.0, "dq_des": 16000.0,
                                         "kp": 0.0, "kd": 4.0, "tau_ff": 0.0},
            "describe command sentinels mismatch")
    require(description["timing"] == {"dt_ns": 2000000, "low_state_tick_step": 2000,
                                       "receive_phase_offset_ns": 1000000,
                                       "receive_poll_budget_ns": 200000,
                                       "scheduled_wake_lateness_max_ns": 500000,
                                       "low_state_receive_age_max_ns": 4000000,
                                       "send_interval_min_ns": 1500000,
                                       "send_interval_max_ns": 2500000},
            "describe timing mismatch")
    require(description["baseline_feedback"] == {
        "pace_command_requested": False, "feedback_keepalive_required": True,
        "keepalive_damping_kd": 0.0,
    }, "describe baseline feedback mismatch")
    require(description["runtime_safety"] == {
        "ownership_monitoring": True,
        "monitor_heartbeat": True,
        "imu_motion_detection": True,
        "ownership_heartbeat_expiry_ns": 1_000_000_000,
    }, "describe runtime safety mismatch")
    require(description["unitree_joint_order"] == list(UNITREE_JOINT_ORDER) and
            description["pace_joint_order"] == [
                "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
                "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
                "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
            ] and
            description["pace_to_unitree_motor_indices"] == [3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8],
            "describe joint map mismatch")
    trace_path = parent / "describe.network.trace"
    descriptor_cwd = parent / "descriptor_cwd"
    descriptor_cwd.mkdir()
    before_entries = sorted(path.name for path in descriptor_cwd.iterdir())
    traced = subprocess.run(
        ["strace", "-f", "-e", "trace=network", "-o", str(trace_path),
         str(binary), "--describe-trial"],
        check=False, capture_output=True, text=True, timeout=15, cwd=descriptor_cwd,
    )
    require(traced.returncode == 0 and traced.stderr == "",
            "describe strace invocation failed")
    network_trace = trace_path.read_text(encoding="ascii")
    require(all("+++ exited" in line for line in network_trace.splitlines()),
            "describe trial issued a network syscall")
    require(before_entries == sorted(path.name for path in descriptor_cwd.iterdir()),
            "describe trial wrote a file in its working directory")
    for args in (("--describe-trial", "--simulate"),
                 ("--describe-trial", "--execute"),
                 ("--describe-trial", "--confirm", "A1_PACE_COLLECT"),
                 ("--describe-trial", "--monitor-fd", "3"),
                 ("--describe-trial", "--output-dir", str(absent))):
        mixed = run(*args)
        require(mixed.returncode == 2 and not absent.exists(),
                f"describe accepted mixed mode: {args}")

with tempfile.TemporaryDirectory(prefix="a1_pace_cli_contract.") as parent_text:
    parent = Path(parent_text)
    absent = parent / "absent"
    alternate = parent / "alternate"
    existing = parent / "existing"
    existing.mkdir()
    marker = existing / "marker"
    marker.write_text("unchanged", encoding="ascii")

    invalid_cases = (
        ((), "missing mode"),
        (("--simulate",), "missing output"),
        (("--output-dir", str(absent)), "missing mode"),
        (("--simulate", "--output-dir", "relative/path"), "relative output"),
        (("--simulate", "--output-dir", str(existing)), "existing output"),
        (("--unknown",), "unknown option"),
        (("--simulate", "--simulate", "--output-dir", str(absent)),
         "duplicate mode"),
        (("--simulate", "--output-dir", str(absent),
          "--output-dir", str(alternate)), "duplicate output"),
        (("--help", "--simulate", "--output-dir", str(absent)),
         "help mixed with work"),
        (("--simulate", "--confirm", "WRONG", "--output-dir", str(absent)),
         "simulate with confirm"),
        (("--simulate", "--monitor-fd", "3", "--output-dir", str(absent)),
         "simulate with monitor fd"),
    )
    override_names = (
        "--kp", "--kd", "--frequency", "--f0", "--f1", "--amplitude",
        "--duration", "--center", "--phase",
    )
    invalid_cases += tuple(
        (("--simulate", "--output-dir", str(absent), option, "1"),
         f"override {option}")
        for option in override_names
    )

    for args, label in invalid_cases:
        require("--execute" not in args,
                "test must never dispatch any execute-shaped request")
        completed = run(*args)
        require(completed.returncode == 2,
                f"{label} returned {completed.returncode}: {args}")
        require(not absent.exists() and not alternate.exists(),
                f"{label} created an output directory")
    require(marker.read_text(encoding="ascii") == "unchanged",
            "existing output directory was modified")

with tempfile.TemporaryDirectory(prefix="a1_pace_simulation.") as parent_text:
    output = Path(parent_text) / "collection"
    completed = run("--simulate", "--output-dir", str(output))
    require(completed.returncode == 0,
            f"simulation failed: {completed.stderr.strip()}")
    require('"status":"PASS"' in completed.stdout,
            "simulation omitted its machine-readable PASS result")
    require(completed.stderr == "", "successful simulation wrote to stderr")
    require(sorted(path.name for path in output.iterdir()) ==
            ["collection.csv", "collection.status.json"],
            "simulation output contains unexpected files")

    csv_path = output / "collection.csv"
    status_path = output / "collection.status.json"
    require(b"\r" not in csv_path.read_bytes(), "CSV is not LF-only")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    expected_status = {
        "schema_version": "a1_pace_collection_status/v1",
        "status": "PASS",
        "trial_valid": True,
        "stop_reason": "",
        "row_count": 15000,
        "fit_window_start": 3000,
        "fit_window_end": 13000,
        "fit_window_count": 10000,
        "dt_s": 0.002,
        "low_state_tick_step": 2000,
        "collector_state": "Complete",
        "dropped_sample_count": 0,
        "collection_mode": "simulation",
    }
    for key, expected in expected_status.items():
        require(status.get(key) == expected,
                f"status {key} mismatch: {status.get(key)!r}")

    counts: Counter[str] = Counter()
    selected: dict[int, dict[str, str]] = {}
    previous_tick: int | None = None
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(CSV_COLUMNS),
                "CSV columns do not match the frozen 176-column contract")
        row_count = 0
        for index, row in enumerate(reader):
            row_count = index + 1
            require(row["sample_index"] == str(index),
                    f"sample index mismatch at row {index}")
            state = expected_state(index)
            require(row["collector_state"] == state,
                    f"collector state mismatch at row {index}")
            counts[state] += 1
            require(row["in_fit_window"] ==
                    ("1" if 3000 <= index < 13000 else "0"),
                    f"fit flag mismatch at row {index}")
            tick = int(row["low_state_tick"])
            require(tick == (index + 1) * 2000,
                    f"tick mismatch at row {index}")
            if previous_tick is not None:
                require(tick - previous_tick == 2000,
                        f"tick step mismatch at row {index}")
            previous_tick = tick
            require(int(row["recv_monotonic_ns"]) ==
                    1_000_000_000 + index * 2_000_000,
                    f"receive timestamp mismatch at row {index}")
            command_row = index >= 1000
            send_text = row["send_monotonic_ns"]
            require(bool(send_text) == command_row,
                    f"send timestamp command gating mismatch at row {index}")
            if command_row:
                require(int(send_text) ==
                        1_000_000_000 + index * 2_000_000 + 1000,
                        f"send timestamp mismatch at row {index}")
            position_row = 1000 <= index < 14000
            for joint in UNITREE_JOINT_ORDER:
                for field in ("q", "dq", "tau_est", "temperature_c"):
                    require(math.isfinite(float(row[f"{joint}_{field}"])),
                            f"non-finite {joint}_{field} at row {index}")
                command_fields = (
                    "excitation_q", "pre_protect_q", "sent_q", "kp", "kd",
                    "dq_des", "tau_ff",
                )
                for field in command_fields:
                    value = row[f"{joint}_{field}"]
                    require(bool(value) == command_row,
                            f"{joint}_{field} command gating mismatch at row {index}")
                    if value:
                        require(math.isfinite(float(value)),
                                f"non-finite {joint}_{field} at row {index}")
                if command_row:
                    require(float(row[f"{joint}_kp"]) == (25.0 if position_row else 0.0),
                            f"kp mode sentinel mismatch for {joint} at row {index}")
                    require(float(row[f"{joint}_kd"]) == (0.5 if position_row else 4.0),
                            f"kd mode sentinel mismatch for {joint} at row {index}")
            require(row["power_v"] == "" and row["power_a"] == "",
                    f"power telemetry must be empty at row {index}")
            if index in {3000, 3001, 3002}:
                selected[index] = dict(row)
        require(row_count == 15000, "simulation did not write 15000 rows")

    require(counts == Counter({
        "Baseline": 1000,
        "CenterRamp": 1000,
        "ChirpRampIn": 1000,
        "Chirp": 10000,
        "ChirpRampOut": 1000,
        "NormalDamping": 1000,
    }), f"collector schedule mismatch: {counts}")

    centers = (0.0, 0.8, -1.5) * 4
    amplitudes = (0.06,) * 12
    directions = (-1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                  -1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    time_s = 0.002
    phase = 2.0 * math.pi * (0.1 * time_s +
                             0.5 * ((10.0 - 0.1) / 20.0) * time_s * time_s)
    distinct_pair = False
    for joint_index, joint in enumerate(UNITREE_JOINT_ORDER):
        first_sent = float(selected[3000][f"{joint}_sent_q"])
        require(first_sent == float32(centers[joint_index]),
                f"first Chirp target mismatch for {joint}")
        measured_1 = float(selected[3001][f"{joint}_q"])
        sent_1 = float(selected[3001][f"{joint}_sent_q"])
        expected_sent_1 = float32(
            centers[joint_index]
            + directions[joint_index] * amplitudes[joint_index] * math.sin(phase)
        )
        require(sent_1 == expected_sent_1,
                f"fixed chirp target mismatch for {joint}")
        distinct_pair = distinct_pair or measured_1 != sent_1
        measured_2 = float(selected[3002][f"{joint}_q"])
        expected_measured_2 = float32(
            measured_1 + 0.2 * (sent_1 - measured_1)
        )
        require(math.isclose(measured_2, expected_measured_2,
                             rel_tol=0.0, abs_tol=2e-8),
                f"first-order response is not applied after finish_send for {joint}")
        velocity_2 = float(selected[3002][f"{joint}_dq"])
        require(velocity_2 * (sent_1 - measured_1) >= 0.0,
                f"measured velocity has the wrong response direction for {joint}")
    require(distinct_pair,
            "measured and same-cycle final desired samples were collapsed")

    before = (file_digest(csv_path), file_digest(status_path))
    refused = run("--simulate", "--output-dir", str(output))
    require(refused.returncode == 2,
            "existing successful output directory was accepted")
    require(before == (file_digest(csv_path), file_digest(status_path)),
            "existing successful output was modified")

source_text = source.read_text(encoding="utf-8")
source_lower = source_text.lower()
for forbidden in ("gogo", "policy"):
    require(forbidden not in source_lower,
            f"collector source contains forbidden capability: {forbidden}")
simulation_start = source_text.find("int run_simulation(")
simulation_end = source_text.find("int run_execute(")
require(0 <= simulation_start < simulation_end,
        "simulation and execute functions are not separated")
simulation_text = source_text[simulation_start:simulation_end]
network_call = re.search(
    r"\b(socket|connect|bind|listen|accept|send|sendto|sendmsg|recv|recvfrom|"
    r"recvmsg|getaddrinfo)\s*\(",
    simulation_text,
    flags=re.IGNORECASE,
)
require(network_call is None, "simulation branch calls a network API")
sleep_call = re.search(r"\b(sleep|usleep|nanosleep|clock_nanosleep)\s*\(",
                       simulation_text)
require(sleep_call is None, "simulation source contains a real-time sleep")
for frozen in (
    "kDtNs = 2000000ULL", "kBaselineCycles = 1000",
    "kCenterRampCycles = 1000", "kRampInCycles = 1000",
    "kChirpCycles = 10000", "kRampOutCycles = 1000",
    "kDampingCycles = 1000", "kKp = 25.0", "kKd = 0.5",
    "validate_chirp", "make_linear_chirp", "PaceSampleBuffer",
    "PositionLimitThenPowerProtect", "begin_cycle", "finalize_protection",
    "finish_send", "write_pace_collection",
):
    require(frozen in source_text, f"simulation source omits contract: {frozen}")
require(source_text.find("validate_chirp") < source_text.find("collector.arm()"),
        "chirp validation does not precede collector arm")
require(source_text.find("collector.begin_cycle") <
        source_text.find("collector.finalize_protection") <
        source_text.find("collector.finish_send"),
        "collector transaction order changed")
require(source_text.find("collector.finish_send") <
        source_text.find("measured_position.values[joint] +="),
        "simulation updates measured position before finish_send")
require(source_text.find("collector.complete()") <
        source_text.find("write_pace_collection"),
        "writer is called before collector completion is checked")

execute_start = source_text.find("int run_execute(")
execute_end = source_text.find("int parse_options(", execute_start)
require(0 <= execute_start < execute_end, "run_execute is missing")
execute_text = source_text[execute_start:execute_end]
for required in (
    "UNITREE_LEGGED_SDK::UDP", "UNITREE_LEGGED_SDK::Safety",
    "UNITREE_LEGGED_SDK::LowCmd", "UNITREE_LEGGED_SDK::LowState",
    "InitCmdData", "StartupTickLock", "BaselineFootDetector",
    "clock_nanosleep", "TIMER_ABSTIME", "to_core_low_state",
    "apply_protection", "finalize_protection", "write_core_command",
    "write_damping_command", "to_core_command", ".SetSend(", ".Send(",
    "finish_send", "write_pace_collection", "sig_atomic_t",
    "kFeedbackStartupTimeoutNs", "feedback_startup_timed_out",
    "feedback_keepalive_required", "send_feedback_keepalive",
    "kBaselineKeepaliveKd",
):
    require(required in source_text,
            f"execute implementation omits contract: {required}")
before_execute = source_text[:execute_start]
for unitree_object in (
    "UNITREE_LEGGED_SDK::UDP", "UNITREE_LEGGED_SDK::Safety",
    "UNITREE_LEGGED_SDK::LowCmd", "UNITREE_LEGGED_SDK::LowState",
):
    require(unitree_object not in before_execute,
            f"Unitree object appears before run_execute: {unitree_object}")
startup_end = execute_text.find("a1_base::PaceCollector collector")
require(startup_end > 0, "collector is not constructed after startup lock")
startup_text = execute_text[:startup_end]
require(".Recv(" in startup_text and ".GetRecv(" in startup_text,
        "startup does not receive LowState")
startup_keepalive = startup_text.find("send_feedback_keepalive")
startup_zero_gain = startup_text.find("kBaselineKeepaliveKd", startup_keepalive)
startup_set_send = startup_text.find(".SetSend(", startup_zero_gain)
startup_send = startup_text.find(".Send(", startup_set_send)
require(0 <= startup_keepalive < startup_zero_gain < startup_set_send < startup_send,
        "startup feedback keepalive does not write zero gain before SetSend/Send")
startup_timeout = startup_text.find("feedback_startup_timed_out")
startup_timeout_exit = startup_text.find("return simulation_error", startup_timeout)
require(0 <= startup_timeout < startup_timeout_exit,
        "startup feedback timeout does not fail before collector arm")
startup_recv = startup_text.find(".Recv(")
startup_receive_gate = startup_text.find("receive_call_completed", startup_recv)
startup_getrecv = startup_text.find(".GetRecv(", startup_recv)
require(startup_recv < startup_receive_gate < startup_getrecv,
        "startup copies LowState before Recv reports a new packet")
require("tick_lock.observe_receive" in startup_text,
        "startup does not preserve tick-lock state across feedback retries")
startup_receive_time = startup_text.find(
    "startup_receive_monotonic_ns", startup_receive_gate)
startup_validate = startup_text.find("validate_low_state", startup_getrecv)
startup_anchor = startup_text.find(
    "startup_last_receive_monotonic_ns =", startup_validate)
require(startup_receive_gate < startup_receive_time < startup_getrecv <
        startup_validate < startup_anchor,
        "startup does not retain the final valid packet host timestamp")
tick_lock_position = execute_text.find("StartupTickLock tick_lock")
chirp_prepare_position = execute_text.find("make_linear_chirp")
buffer_prepare_position = execute_text.find("PaceSampleBuffer buffer")
require(0 <= chirp_prepare_position < tick_lock_position and
        0 <= buffer_prepare_position < tick_lock_position < startup_end,
        "chirp and 16k sample buffer must be prepared before tick locking")
loop_start = execute_text.find("while (!collector.complete())")
require(loop_start > startup_end, "execute loop does not run to Complete")
arm_position = execute_text.find("collector.arm()", startup_end)
pre_arm_imu_position = execute_text.find("pre_arm_imu_sample_count")
pre_arm_imu_finalize = execute_text.find(
    "imu_detector.finalize_baseline()", pre_arm_imu_position)
tick_lock_ready = execute_text.find("if (tick_lock.ready()) break;")
origin_position = execute_text.find("origin_monotonic_ns", arm_position)
phase_alignment = execute_text.find(
    "next_control_wake_after_consumed_packet", arm_position)
require(startup_end < arm_position < phase_alignment < origin_position <
        loop_start,
        "control origin is not projected from the locked packet phase after arm")
require(0 <= tick_lock_ready < pre_arm_imu_position < pre_arm_imu_finalize <
        startup_end < arm_position,
        "pre-arm IMU baseline is not after feedback tick lock and before arm")
pre_arm_imu_text = execute_text[pre_arm_imu_position:arm_position]
require("while (pre_arm_imu_sample_count < kBaselineImuSampleCount)" in
        pre_arm_imu_text,
        "pre-arm IMU baseline does not collect exactly the required sample count")
require(pre_arm_imu_text.find("ownership_gate.poll") <
        pre_arm_imu_text.find("send_feedback_keepalive"),
        "pre-arm IMU keepalive is not gated by ownership polling")
require("kDtNs" in pre_arm_imu_text and "clock_nanosleep" in pre_arm_imu_text,
        "pre-arm IMU baseline does not retain the 2ms feedback cadence")
pre_arm_recv = pre_arm_imu_text.find("pre_arm_receive_status = udp.Recv()")
pre_arm_phase_alignment = pre_arm_imu_text.find(
    "next_control_wake_after_consumed_packet"
)
pre_arm_initial_sleep = pre_arm_imu_text.find(
    "clock_nanosleep", pre_arm_phase_alignment
)
require(0 <= pre_arm_phase_alignment < pre_arm_initial_sleep < pre_arm_recv,
        "pre-arm IMU baseline does not wait for the next feedback phase before "
        "its first receive")
pre_arm_receive_gate = pre_arm_imu_text.find(
    "receive_call_completed", pre_arm_recv)
pre_arm_poll_budget = pre_arm_imu_text.find(
    "receive_poll_budget_remaining", pre_arm_receive_gate)
pre_arm_poll_yield = pre_arm_imu_text.find("sched_yield", pre_arm_poll_budget)
pre_arm_post_yield_budget = pre_arm_imu_text.find(
    "receive_poll_budget_remaining", pre_arm_poll_yield)
pre_arm_retry_recv = pre_arm_imu_text.find(
    "pre_arm_receive_status = udp.Recv()", pre_arm_post_yield_budget)
pre_arm_getrecv = pre_arm_imu_text.find(".GetRecv(", pre_arm_recv)
require(pre_arm_recv < pre_arm_receive_gate < pre_arm_poll_budget <
        pre_arm_poll_yield < pre_arm_post_yield_budget < pre_arm_retry_recv <
        pre_arm_getrecv and
        "pre_arm_imu_scheduled_wake_monotonic_ns" in
        pre_arm_imu_text[pre_arm_poll_budget:pre_arm_post_yield_budget] and
        "kReceivePollBudgetNs" in
        pre_arm_imu_text[pre_arm_poll_budget:pre_arm_post_yield_budget],
        "pre-arm IMU receive lacks the control-loop bounded retry budget")
pre_arm_receive_time = pre_arm_imu_text.find(
    "pre_arm_receive_monotonic_ns", pre_arm_retry_recv)
pre_arm_receive_anchor = pre_arm_imu_text.find(
    "startup_last_receive_monotonic_ns = pre_arm_receive_monotonic_ns",
    pre_arm_receive_time)
require(pre_arm_retry_recv < pre_arm_receive_time < pre_arm_getrecv <
        pre_arm_receive_anchor,
        "pre-arm IMU packet does not refresh control phase alignment")
require(execute_text.count("imu_detector.finalize_baseline()") == 1,
        "IMU baseline finalization is not confined to pre-arm startup")
require("kReceivePhaseOffsetNs = 1000000ULL" in source_text,
        "control wake phase is not offset 1ms after the receive packet")
loop_text = execute_text[loop_start:]
require("imu_detector.record_baseline" not in loop_text and
        "imu_detector.finalize_baseline" not in loop_text,
        "collector control loop still performs IMU baseline work")
main_deadline_check = loop_text.find("position_send_deadline_expired")
main_set_send = loop_text.find(".SetSend(", main_deadline_check)
main_send = loop_text.find(".Send(", main_set_send)
main_send_time = loop_text.find("send_result.send_monotonic_ns", main_send)
main_snapshot = loop_text.find("to_core_command", main_send_time)
main_send_finish = loop_text.find("collector.finish_send", main_snapshot)
require(main_deadline_check < main_set_send < main_send < main_send_time <
        main_snapshot < main_send_finish,
        "main send snapshot work delays SetSend/Send after deadline fallback")
loop_recv = loop_text.find(".Recv(")
loop_receive_gate = loop_text.find("receive_call_completed", loop_recv)
loop_getrecv = loop_text.find(".GetRecv(", loop_recv)
loop_poll_budget = loop_text.find("receive_poll_budget_remaining", loop_recv)
loop_poll_yield = loop_text.find("sched_yield", loop_poll_budget)
loop_post_yield_budget = loop_text.find(
    "receive_poll_budget_remaining", loop_poll_yield)
loop_retry_recv = loop_text.find(".Recv(", loop_post_yield_budget)
require(loop_recv < loop_receive_gate < loop_poll_budget < loop_poll_yield <
        loop_post_yield_budget < loop_retry_recv < loop_getrecv,
        "control loop lacks a gated <=200us no-packet retry budget")
require("kReceivePollBudgetNs = 200000ULL" in source_text,
        "control receive poll budget exceeds the 200us allowance")
ordered_tokens = (
    "clock_nanosleep", ".Recv(", ".GetRecv(", "to_core_low_state",
    "collector.begin_cycle", "apply_protection", "finalize_protection",
    "write_core_command", "final_pre_send", ".SetSend(", ".Send(",
    "collector.finish_send",
)
positions = [loop_text.find(token) for token in ordered_tokens]
require(all(position >= 0 for position in positions) and
        positions == sorted(positions),
        f"execute transaction order changed: {positions}")
command_gate = loop_text.find("if (send_plan.command_requested)")
require(0 <= command_gate < loop_text.find(".SetSend("),
        "Baseline/no-command path is not gated before send")
baseline_feedback_decision = loop_text.find("feedback_keepalive_required")
baseline_finish = loop_text.find("collector.finish_send")
baseline_keepalive_send = loop_text.find(
    "send_feedback_keepalive()", baseline_finish)
require(0 <= baseline_feedback_decision < baseline_finish <
        baseline_keepalive_send,
        "Baseline feedback keepalive is not sent after its collector transaction")
require("collector.finish_send" not in
        loop_text[baseline_finish + len("collector.finish_send"):
                  baseline_keepalive_send],
        "feedback keepalive must not create a second PACE transaction")
require("position_send_deadline_expired" in loop_text,
        "final pre-send position deadline is not checked")
require("safety_send_requires_finish" in execute_text,
        "SafetySendRequired acknowledgement semantics are not used")
require(execute_text.count("if (!handle_safety_send(outcome))") == 3,
        "begin/finalize/finish must all observe failed safety sends or acks")
for forbidden_safety_exit in (
    "begin-cycle safety send failed",
    "protection safety send failed",
    "finish safety send failed",
):
    require(forbidden_safety_exit not in execute_text,
            "failed safety damping must retry instead of exiting: "
            f"{forbidden_safety_exit}")
require("bool safety_transport_failure_seen = false;" in execute_text and
        execute_text.count("safety_transport_failure_seen = true;") == 3,
        "all safety transport failures must be latched without loop logging")
continuing_safety_branches = re.findall(
    r"if \(!handle_safety_send\(outcome\)\) \{\s*"
    r"safety_transport_failure_seen = true;\s*\}\s*"
    r"\+\+cycle;\s*continue;",
    loop_text,
)
require(len(continuing_safety_branches) == 2,
        "begin/finalize safety failures must advance into the next retry cycle")
finish_safety_guard = loop_text.rfind("if (!handle_safety_send(outcome))")
finish_safety_advance = loop_text.find("++cycle;", finish_safety_guard)
require(0 <= finish_safety_guard < finish_safety_advance,
        "finish safety failure does not advance into the next retry cycle")
require("!safety_transport_failure_seen" in execute_text,
        "a recovered safety transport failure could still report PASS")
foot_finalize = loop_text.find("foot_detector.finalize_baseline")
main_finish = loop_text.find("collector.finish_send")
cycle_advance_after_finalize = loop_text.find("++cycle;", foot_finalize)
require(loop_text.count("foot_detector.finalize_baseline") == 1 and
        main_finish < foot_finalize < cycle_advance_after_finalize,
        "baseline foot statistics must run after the last Baseline finish_send "
        "and before the next cycle sleep")
require(loop_text.find("collector.complete()") <
        loop_text.find("write_pace_collection"),
        "execute writer runs before collector Complete")

main_start = source_text.find("int main(")
main_text = source_text[main_start:]
require(main_text.find("parse_options") < main_text.find("run_execute"),
        "main dispatches execute before full CLI parsing")

cmake_text = cmake.read_text(encoding="utf-8")
require("add_executable(a1_pace_collect_real" in cmake_text,
        "collector target is not registered")
link_match = re.search(
    r"target_link_libraries\(\s*a1_pace_collect_real\s+(.*?)\)",
    cmake_text,
    flags=re.DOTALL,
)
require(link_match is not None, "collector target has no link contract")
link_tokens = re.findall(r"[A-Za-z0-9_:+.-]+", link_match.group(1))
link_tokens = [token for token in link_tokens
               if token not in {"PRIVATE", "PUBLIC", "INTERFACE"}]
require(link_tokens == [
    "a1_pace_collection_io", "a1_pace_collect_support",
    "a1_unitree_lowlevel_common",
    "unitree_legged_sdk_amd64", "UNITREE_LCM_LIBRARY", "pthread",
], f"execute target link contract mismatch: {link_tokens}")
require(all("gogo" not in token.lower() and "policy" not in token.lower()
            for token in link_tokens), "collector target links policy code")

linkage = subprocess.run(
    ["ldd", str(binary)], check=False, capture_output=True, text=True, timeout=5
)
require(linkage.returncode == 0, "collector ldd failed")
require("unitree_legged_sdk" in linkage.stdout.lower() and
        "liblcm" in linkage.stdout.lower(),
        "execute-capable ELF does not load the pinned Unitree runtime")

isolation_text = isolation_script.read_text(encoding="utf-8")
require(isolation_text.count("strace -f -qq -e trace=network") == 2,
        "help and simulation must each run under a network-only strace")
require('"$binary" --help' in isolation_text,
        "isolation script does not trace --help")
require('"$binary" --simulate --output-dir "$output_directory"' in
        isolation_text, "isolation script does not trace simulation")
for trace_name in ("help_trace_file", "simulation_trace_file"):
    require(trace_name in isolation_text and
            f'[[ -s "${trace_name}" ]]' in isolation_text,
            f"isolation script does not require an empty {trace_name}")

dryrun_text = dryrun_wrapper.read_text(encoding="utf-8")
execute_wrapper_text = execute_wrapper.read_text(encoding="utf-8")
finalize_text = finalize_wrapper.read_text(encoding="utf-8")
for wrapper_name, wrapper_text in (
    ("dry-run", dryrun_text),
    ("execute", execute_wrapper_text),
    ("finalize", finalize_text),
):
    require("set -euo pipefail" in wrapper_text,
            f"{wrapper_name} wrapper is not fail-closed")
    for forbidden_option in (
        "--kp", "--kd", "--frequency", "--f0", "--f1",
        "--amplitude", "--duration", "--center", "--phase",
    ):
        require(forbidden_option not in wrapper_text,
                f"{wrapper_name} wrapper exposes {forbidden_option}")
    require("pack_a1_pace_data.py" not in wrapper_text,
            f"{wrapper_name} wrapper still invokes the obsolete packer")

for wrapper_name, wrapper_text in (
    ("dry-run", dryrun_text),
    ("execute", execute_wrapper_text),
):
    require('[[ $# -ne 1 ]]' in wrapper_text,
            f"{wrapper_name} wrapper does not require exactly one argument")
    require('[[ "${OUTPUT_DIR}" != /* ]]' in wrapper_text,
            f"{wrapper_name} wrapper accepts a relative output path")
    require('[[ -e "${OUTPUT_DIR}" || -L "${OUTPUT_DIR}" ]]' in wrapper_text,
            f"{wrapper_name} wrapper accepts an existing output path")
    output_parent = wrapper_text.find(
        'OUTPUT_PARENT="$(dirname -- "${OUTPUT_DIR}")"')
    parent_writable_guard = wrapper_text.find('! -w "${OUTPUT_PARENT}"')
    if wrapper_name == "dry-run":
        parent_exists_guard = wrapper_text.find('! -d "${OUTPUT_PARENT}"')
        require(0 <= output_parent < parent_exists_guard < parent_writable_guard,
                "dry-run wrapper does not require a writable output parent")
    else:
        parent_no_symlink_guard = wrapper_text.find(
            'require_no_symlink_directory "${OUTPUT_PARENT}"')
        require(0 <= output_parent < parent_no_symlink_guard < parent_writable_guard,
                "physical wrapper does not require a writable no-symlink output parent")

require('[[ $# -ne 4 ]]' in finalize_text,
        "finalization wrapper does not require mode, raw output, evidence, and serial")
require('case "${MODE}" in' in finalize_text and
        '--simulation|--physical)' in finalize_text,
        "finalization wrapper does not expose the two explicit non-motion modes")
require('"${OUTPUT_DIR}" != /*' in finalize_text and
        '"${EVIDENCE_DIR}" != /*' in finalize_text,
        "finalization wrapper accepts relative raw/evidence paths")
require('realpath -e -- "${candidate}"' in finalize_text and
        'require_no_symlink_directory "${OUTPUT_DIR}"' in finalize_text and
        'require_no_symlink_directory "${EVIDENCE_DIR}"' in finalize_text,
        "finalization wrapper does not reject unavailable or symlinked raw/evidence directories")

require(dryrun_text.count("--simulate") == 1 and
        "--execute" not in dryrun_text and
        "A1_PACE_COLLECT" not in dryrun_text,
        "dry-run wrapper exposes a physical execute path")
require("PACE_REPO_ROOT" not in dryrun_text and
        "PACE_DATA_DIR" not in dryrun_text and
        "gogo_learn.pace.convert_trial" not in dryrun_text,
        "raw dry-run wrapper performs fitter publication or conversion")
for forbidden_network_tool in ("ssh", "curl", "wget", "nc", "ping"):
    require(re.search(rf"\b{forbidden_network_tool}\b", dryrun_text) is None,
            f"dry-run wrapper contains network tool {forbidden_network_tool}")
dry_build = dryrun_text.find(
    'bash "${BUILD_SCRIPT}" --target a1_pace_collect_real')
dry_simulate = dryrun_text.find(
    '"${BINARY}" --simulate --output-dir "${OUTPUT_DIR}"')
dry_descriptor = dryrun_text.find('"${BINARY}" --describe-trial')
require(0 <= dry_build < dry_simulate < dry_descriptor,
        "raw dry-run wrapper order must be build, simulate, descriptor")

require('WATCHDOG="${SCRIPT_DIR}/a1_pace_ownership_watchdog.py"' in
        execute_wrapper_text,
        "physical wrapper does not select the external watchdog")
require('realpath -e -- "${candidate}"' in execute_wrapper_text and
        'require_no_symlink_directory "${OUTPUT_PARENT}"' in execute_wrapper_text and
        'require_no_symlink_directory "${EVIDENCE_DIR}"' in execute_wrapper_text,
        "physical wrapper does not reject symlinked output/evidence ancestors")
require('mkdir --mode=0700 -- "${OUTPUT_DIR}"' in execute_wrapper_text,
        "physical wrapper does not atomically reserve raw output before motion")
require('python3 "${WATCHDOG}"' in execute_wrapper_text and
        '--command-record "${COMMAND_RECORD_PATH}"' in execute_wrapper_text,
        "physical wrapper does not hand execute to the watchdog with a record")
require("--execute" not in execute_wrapper_text,
        "physical wrapper bypasses the watchdog with a direct execute command")
require("gogo_learn.pace.convert_trial" not in execute_wrapper_text,
        "physical wrapper converts before post-collection video evidence is bound")
require('PROVENANCE_TOOL="${A1_BASE_ROOT}/tools/build_a1_pace_real_provenance.py"' in
        execute_wrapper_text and
        "--preflight-physical-evidence" in execute_wrapper_text and
        '"${PRECOLLECTION_EVIDENCE_PATH}"' in execute_wrapper_text,
        "physical wrapper does not freeze strict pre-collection evidence")
execute_serial = execute_wrapper_text.find('A1_PACE_ROBOT_SERIAL')
execute_evidence = execute_wrapper_text.find('A1_PACE_EVIDENCE_DIR')
execute_descriptor = execute_wrapper_text.find('"${BINARY}" --describe-trial')
execute_precollection = execute_wrapper_text.find("--preflight-physical-evidence")
execute_reservation = execute_wrapper_text.find('mkdir --mode=0700 -- "${OUTPUT_DIR}"')
execute_tty = execute_wrapper_text.find('[[ -t 0 && -t 1 ]]')
execute_checklist = execute_wrapper_text.find("Support box")
execute_read = execute_wrapper_text.find("read -r")
execute_watchdog = execute_wrapper_text.find('python3 "${WATCHDOG}"')
execute_status = execute_wrapper_text.find('collection_mode')
require(0 <= execute_serial < execute_evidence < execute_reservation <
        execute_descriptor < execute_precollection < execute_tty < execute_checklist <
        execute_read < execute_watchdog < execute_status,
        "physical wrapper validates evidence, confirms readiness, then watchdogs raw collection")
require('collection_mode") != "execute"' in execute_wrapper_text,
        "physical wrapper does not reject a simulation status")
for checklist_text in ("Support box", "feet", "E-stop", "clearance"):
    require(checklist_text in execute_wrapper_text,
            f"execute checklist omits {checklist_text}")
require("All four feet remain clear of the ground, support box, and cables "
        "for the entire collection." in execute_wrapper_text and
        "full joint-motion clearance" in execute_wrapper_text,
        "execute checklist does not prohibit contact through the full trial")
require(execute_wrapper_text.count("A1_PACE_COLLECT") >= 2 and
        '[[ "${CONFIRMATION}" != "A1_PACE_COLLECT" ]]' in
        execute_wrapper_text,
        "execute wrapper lacks exact interactive confirmation")
require('"${BINARY}" --describe-trial' in execute_wrapper_text and
        '"${COMMAND_RECORD_PATH}"' in execute_wrapper_text and
        '"${OUTPUT_DIR}/precollection_evidence.json"' in execute_wrapper_text,
        "physical wrapper does not retain descriptor and watchdog command evidence")

require('PROVENANCE_TOOL="${A1_BASE_ROOT}/tools/build_a1_pace_real_provenance.py"' in
        finalize_text,
        "finalization wrapper does not use the provenance producer")
require("gogo_learn.pace.convert_trial" in finalize_text and
        '"${ISAACLAB_SH}" -p -m' in finalize_text,
        "finalization wrapper does not use the official gogo converter")
require('collection_mode") != expected_collection_mode' in finalize_text,
        "finalization wrapper does not bind status mode to its requested mode")
require('"collector_sha256"' in finalize_text and
        "collector binary changed after collection" in finalize_text,
        "physical finalization does not bind the current collector to the launched executable")
require('argv[-3:] != ["--output-dir", output_dir, "--reserved-output-dir"]' in
        finalize_text,
        "physical finalization does not bind the pre-reserved collector output")
require('PRECOLLECTION_EVIDENCE_SNAPSHOT="${OUTPUT_DIR}/precollection_evidence.json"' in
        finalize_text and
        "--precollection-evidence-snapshot" in finalize_text,
        "physical finalization does not require the pre-collection evidence snapshot")
require('if [[ "${MODE}" == "--physical" ]]; then' in finalize_text and
        'if [[ -v "${override_name}" ]]; then' in finalize_text,
        "physical finalization does not gate converter overrides")
for override_name in PHYSICAL_FINALIZER_OVERRIDE_NAMES:
    require(override_name in finalize_text,
            f"physical finalization permits override {override_name}")
require('"${PROVENANCE_TOOL}"' in finalize_text and
        '--raw-csv "${CSV_PATH}"' in finalize_text and
        '--manifest "${PROVENANCE_DIR}/manifest.json"' in finalize_text and
        '--trial-plan "${PROVENANCE_DIR}/realized_plan.json"' in finalize_text and
        '--output "${ARTIFACT}"' in finalize_text and
        '--report "${CONVERSION_REPORT}"' in finalize_text,
        "finalization wrapper does not pass the frozen raw/provenance contract to gogo")
finalize_status = finalize_text.find('collection_mode") != expected_collection_mode')
finalize_provenance = finalize_text.find('python3 "${PROVENANCE_TOOL}"')
finalize_converter = finalize_text.find("gogo_learn.pace.convert_trial")
finalize_report = finalize_text.find('output_sha256')
require(0 <= finalize_status < finalize_provenance < finalize_converter < finalize_report,
        "finalization order must be status, provenance, gogo conversion, report validation")
require("--execute" not in finalize_text,
        "finalization wrapper contains a robot-motion capability")
require("PACE_DATA_DIR" not in finalize_text and
        "chirp_data.raw.manifest.json" not in finalize_text,
        "finalization wrapper publishes directly into the PACE canonical directory")

with tempfile.TemporaryDirectory(prefix="a1_pace_wrapper_contract.") as root_text:
    root = Path(root_text)
    absent = root / "absent"
    existing = root / "existing"
    existing.mkdir()
    invalid_dryrun_cases = (
        (),
        ("relative/output",),
        (str(existing),),
        (str(absent), "extra"),
    )
    for args in invalid_dryrun_cases:
        completed = subprocess.run(
            ["bash", str(dryrun_wrapper), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        require(completed.returncode == 2,
                f"invalid dry-run arguments returned {completed.returncode}: {args}")
        require(not absent.exists(),
                "invalid dry-run arguments created the output directory")

    missing_parent_output = root / "missing-parent" / "collection"
    unwritable_parent = root / "unwritable-parent"
    unwritable_parent.mkdir()
    unwritable_parent.chmod(0o555)
    unwritable_parent_output = unwritable_parent / "collection"
    for output, label in (
        (missing_parent_output, "missing output parent"),
        (unwritable_parent_output, "unwritable output parent"),
    ):
        completed = subprocess.run(
            ["bash", str(dryrun_wrapper), str(output)],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        require(completed.returncode == 2,
                f"{label} returned {completed.returncode}")
        require(not output.exists(), f"{label} created the output directory")

    physical_evidence = root / "physical-evidence"
    physical_evidence.mkdir()
    physical_environment = os.environ.copy()
    physical_environment.update({
        "A1_PACE_ROBOT_SERIAL": "A1-TEST-NO-MOTION",
        "A1_PACE_EVIDENCE_DIR": str(physical_evidence),
    })
    real_parent = root / "real-output-parent"
    real_parent.mkdir()
    linked_parent = root / "linked-output-parent"
    try:
        linked_parent.symlink_to(real_parent, target_is_directory=True)
    except (OSError, NotImplementedError):
        linked_parent = None
    if linked_parent is not None:
        redirected_output = linked_parent / "collection"
        redirected = subprocess.run(
            ["bash", str(execute_wrapper), str(redirected_output)],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
            env=physical_environment,
        )
        require(redirected.returncode == 2 and "must not contain a symlink" in
                redirected.stderr,
                "physical wrapper accepted an output path with a symlink ancestor")
        require(not (real_parent / "collection").exists(),
                "symlinked physical output path created a redirected reservation")

    real_evidence = root / "real-evidence"
    real_evidence.mkdir()
    linked_evidence = root / "linked-evidence"
    try:
        linked_evidence.symlink_to(real_evidence, target_is_directory=True)
    except (OSError, NotImplementedError):
        linked_evidence = None
    if linked_evidence is not None:
        evidence_output = root / "evidence-link-output"
        linked_evidence_environment = physical_environment.copy()
        linked_evidence_environment["A1_PACE_EVIDENCE_DIR"] = str(linked_evidence)
        redirected = subprocess.run(
            ["bash", str(execute_wrapper), str(evidence_output)],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
            env=linked_evidence_environment,
        )
        require(redirected.returncode == 2 and "must not contain a symlink" in
                redirected.stderr,
                "physical wrapper accepted an evidence path with a symlink ancestor")
        require(not evidence_output.exists(),
                "symlinked evidence path reserved an output directory")

with tempfile.TemporaryDirectory(prefix="a1_pace_wrapper_isolation.") as root_text:
    root = Path(root_text)
    output = root / "collection"
    trace = root / "network.trace"
    completed = subprocess.run(
        [
            "strace", "-f", "-qq", "-e", "trace=network",
            "-o", str(trace), "bash", str(dryrun_wrapper), str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    require(completed.returncode == 0,
            "straced raw collector dry-run failed: " + completed.stderr.strip())
    for name in ("collection.csv", "collection.status.json", "trial_descriptor.json"):
        require((output / name).is_file(),
                f"straced raw collector dry-run did not publish {name}")
    with (output / "collection.csv").open("r", encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream)
        baseline_end = next(row for index, row in enumerate(reader) if index == 999)
    baseline_q = float(baseline_end["FR_hip_q"])
    require(baseline_q == float32(baseline_q),
            "simulation LowState q must cross the same float32 wire boundary as hardware")
    unexpected_trace = [
        line for line in trace.read_text(encoding="utf-8").splitlines()
        if line.strip() and "--- SIGCHLD" not in line
    ]
    require(not unexpected_trace,
            "network syscall observed in raw dry-run wrapper: " +
            " | ".join(unexpected_trace[:5]))

    evidence = root / "simulation-evidence"
    write_simulation_evidence(
        evidence,
        descriptor=output / "trial_descriptor.json",
        csv_path=output / "collection.csv",
        robot_serial="A1-SIM-FINALIZER-001",
    )
    clean_a1_root = create_clean_a1_snapshot(
        source.parents[2], root / "clean-a1-source",
    )
    finalizer_environment = os.environ.copy()
    finalizer_environment.update({
        "A1_PACE_A1_BASE_ROOT": str(clean_a1_root),
        "A1_PACE_COLLECTOR_BINARY": str(binary),
    })

    # Physical finalization must always use its deployed, attested converter paths.
    # Deliberately remove the simulation-only overrides before testing physical gates.
    physical_override_values = {
        "A1_PACE_A1_BASE_ROOT": str(root),
        "A1_PACE_COLLECTOR_BINARY": "/bin/true",
        "ISAACLAB_SH": "/bin/true",
        "ISAACLAB_ROOT": str(root),
        "A1_PACE_GOGO_ROOT": str(root),
        "PACE_REPO_ROOT": str(root),
        "UNITREE_LEGGED_SDK_ROOT": str(root),
        "A1_PACE_JSONSCHEMA_PATH": str(root),
    }
    require(tuple(physical_override_values) == PHYSICAL_FINALIZER_OVERRIDE_NAMES,
            "physical override regression set is incomplete")
    physical_environment = os.environ.copy()
    for variable in physical_override_values:
        physical_environment.pop(variable, None)

    # The physical snapshot's contents are intentionally irrelevant here: this
    # test reaches the earlier status-mode gate without running provenance.
    physical_snapshot = output / "precollection_evidence.json"
    physical_snapshot.write_text("{}\n", encoding="ascii")
    for variable, value in physical_override_values.items():
        overridden_environment = physical_environment.copy()
        overridden_environment[variable] = value
        overridden = subprocess.run(
            [
                "bash", str(finalize_wrapper), "--physical", str(output),
                str(evidence), "A1-SIM-FINALIZER-001",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
            env=overridden_environment,
        )
        require(
            overridden.returncode != 0 and
            f"{variable} is only permitted for simulation finalization" in
            overridden.stderr,
            f"physical finalizer accepted converter override {variable}: " +
            overridden.stderr.strip(),
        )
    wrong_mode = subprocess.run(
        [
            "bash", str(finalize_wrapper), "--physical", str(output),
            str(evidence), "A1-SIM-FINALIZER-001",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env=physical_environment,
    )
    require(wrong_mode.returncode != 0 and
            "collection status does not match finalization mode" in
            wrong_mode.stderr,
            "physical finalizer did not reach the status-mode guard: " +
            wrong_mode.stderr.strip())
    linked_raw_output = root / "linked-raw-output"
    linked_raw_evidence = root / "linked-raw-evidence"
    try:
        linked_raw_output.symlink_to(output, target_is_directory=True)
        linked_raw_evidence.symlink_to(evidence, target_is_directory=True)
    except (OSError, NotImplementedError):
        linked_raw_output = None
    if linked_raw_output is not None:
        for raw_path, evidence_path, expected_label in (
            (linked_raw_output, evidence, "raw output"),
            (output, linked_raw_evidence, "evidence"),
        ):
            redirected = subprocess.run(
                [
                    "bash", str(finalize_wrapper), "--physical", str(raw_path),
                    str(evidence_path), "A1-SIM-FINALIZER-001",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
                env=physical_environment,
            )
            require(
                redirected.returncode == 2 and
                f"{expected_label} directory must not contain a symlink" in
                redirected.stderr,
                f"physical finalizer accepted a symlinked {expected_label} path: " +
                redirected.stderr.strip(),
            )
    physical_snapshot.unlink()
    finalized = subprocess.run(
        [
            "bash", str(finalize_wrapper), "--simulation", str(output),
            str(evidence), "A1-SIM-FINALIZER-001",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
        env=finalizer_environment,
    )
    require(finalized.returncode == 0,
            "simulation finalizer failed: " + finalized.stderr.strip())
    for name in (
        "manifest.json", "realized_plan.json", "chirp_data.pt",
        "conversion.report.json",
    ):
        require((output / name).is_file(),
                f"simulation finalizer did not publish {name}")
    conversion = json.loads(
        (output / "conversion.report.json").read_text(encoding="ascii")
    )
    require(conversion.get("status") == "PASS" and
            conversion.get("output_sha256") == file_digest(output / "chirp_data.pt"),
            "simulation finalizer report does not bind the official tensor")

build_text = build_script.read_text(encoding="utf-8")
require(
    "${UNITREE_LEGGED_SDK_ROOT:-/home/changba01/A1_Base-main/external/"
    "unitree_legged_sdk_v3.3.1}" in build_text,
    "build script does not default to the deployed Unitree SDK",
)
require(
    "${UNITREE_LCM_ROOT:-/home/changba01/A1_Base-main/external/lcm-local}"
    in build_text,
    "build script does not default to the deployed LCM runtime",
)
require('echo "Built: ${BUILD_DIR}/a1_pace_collect_real"' in build_text,
        "build script does not report the collector binary")
require('[[ $# -eq 2 && "$1" == "--target" && ' in build_text and
        '"$2" == "a1_pace_collect_real" ]]' in build_text and
        'cmake --build "${BUILD_DIR}" "${BUILD_ARGS[@]}"' in build_text,
        "build script lacks the one collector-only target form")
for forbidden_network_tool in ("ssh", "curl", "wget", "nc", "ping"):
    require(re.search(rf"\b{forbidden_network_tool}\b", build_text) is None,
            f"build script contains network tool {forbidden_network_tool}")
require("--execute" not in build_text,
        "build script exposes the collector execute capability")

ownership_text = ownership_preflight.read_text(encoding="utf-8")
ownership_lower = ownership_text.lower()
require("runpy" not in ownership_text and
        "a1_control_ownership_check.py" not in ownership_text,
        "ownership preflight still delegates to the missing checker")
for forbidden_mutator in ("kill", "pkill", "systemctl", "shutdown",
                          "reboot", "sudo"):
    require(re.search(rf"\b{forbidden_mutator}\b", ownership_lower) is None,
            f"ownership preflight contains mutator: {forbidden_mutator}")
for forbidden_file_write in ("write_text", "write_bytes", ".unlink(",
                             ".remove(", "open(\"w", "open('w"):
    require(forbidden_file_write not in ownership_text,
            f"ownership preflight writes local state: {forbidden_file_write}")
require('["ps", "-eo", "pid=,user=,args="]' in ownership_text,
        "ownership preflight does not read local process ownership")
require('REMOTE_PROCESS_COMMAND = "ps -eo pid=,user=,args="' in
        ownership_text and '"ssh"' in ownership_text,
        "ownership preflight does not use a read-only UP-board process check")
require('"BatchMode=no"' in ownership_text and
        '"BatchMode=yes"' not in ownership_text,
        "ownership preflight assumes an unverified passwordless SSH key")
for ssh_option in (
    '"StrictHostKeyChecking=ask"',
    '"UserKnownHostsFile=/dev/null"',
    '"GlobalKnownHostsFile=/dev/null"',
    '"UpdateHostKeys=no"',
    "timeout=60",
):
    require(ssh_option in ownership_text,
            f"ownership preflight SSH prompt/write boundary omits {ssh_option}")
for remote_owner in ("A1_sport", "keep_program"):
    require(remote_owner in ownership_text,
            f"ownership preflight omits remote owner {remote_owner}")
ownership_main = ownership_text[ownership_text.find("def main("):]
argument_guard = ownership_main.find("if arguments:")
local_read = ownership_main.find("read_local_processes()")
remote_read = ownership_main.find("read_remote_processes()")
require(0 <= argument_guard < local_read < remote_read,
        "ownership CLI arguments are not rejected before process/SSH access")

ownership_spec = importlib.util.spec_from_file_location(
    "a1_ownership_preflight_contract", ownership_preflight
)
require(ownership_spec is not None and ownership_spec.loader is not None,
        "cannot load ownership preflight for pure parser tests")
ownership_module = importlib.util.module_from_spec(ownership_spec)
ownership_spec.loader.exec_module(ownership_module)
local_inventory = "\n".join((
    "101 root /opt/a1_pace_collect_real --simulate",
    "102 user grep a1_pace_collect_real /tmp/source.txt",
    "103 user python3 -c 'print(\"a1_rl_policy_real\")'",
))
require(ownership_module.local_competitors(local_inventory) == [
            "101 root /opt/a1_pace_collect_real --simulate"
        ], "ownership argv matching misses a sender or flags command text")
remote_inventory = "\n".join((
    "201 unitree /home/unitree/A1_sport",
    "202 unitree bash /home/unitree/keep_program_alive.sh",
    "203 unitree grep A1_sport /tmp/process-note.txt",
))
require(ownership_module.remote_owners(remote_inventory) == [
            "201 unitree /home/unitree/A1_sport",
            "202 unitree bash /home/unitree/keep_program_alive.sh",
        ], "ownership UP-board matching misses owners or flags command text")
guard_result = subprocess.run(
    [sys.executable, str(ownership_preflight), "unexpected"],
    check=False,
    capture_output=True,
    text=True,
    timeout=5,
)
require(guard_result.returncode == 2,
        "ownership preflight does not reject extra CLI arguments")

plan_text = plan.read_text(encoding="utf-8")
for task5_file in (
    "scripts/03_check_real_ownership.py",
    "scripts/21_build_unitree_sdk_rl.sh",
    "scripts/28_a1_pace_collector_dryrun.sh",
    "scripts/29_a1_pace_collector_execute.sh",
    "real/unitree_sdk_rl/CMakeLists.txt",
    "real/unitree_sdk_rl/test_a1_pace_collect_cli.py",
):
    require(task5_file in plan_text,
            f"Task 5 plan omits required file: {task5_file}")

print("PASS a1_pace_collect_cli")
