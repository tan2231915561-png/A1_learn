#!/usr/bin/env python3
"""Kinematic MuJoCo replay for the approved A1 MPC AMP motion catalog."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import threading
import time
from typing import Iterator, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gogo_learn.dreamwaq.amp_motion import AMP_JOINT_ORDER
from gogo_learn.dreamwaq.mpc_amp_mujoco import (
    MotionEntry,
    RecordedState,
    apply_recorded_state,
    build_mujoco_binding,
    interpolate_motion_state,
    load_motion_catalog,
    resolve_manifest_path,
    select_motion_entries,
)
from gogo_learn.dreamwaq.mpc_amp_replay import ReplayMotion, load_replay_motion


DEFAULT_DATASET = REPO_ROOT / "data/amp/a1_pace_mpc_v3_actual_merged_state_transitions_20260912"
KEY_SPACE = 32
KEY_ESCAPE = 256
KEY_RIGHT = 262
KEY_LEFT = 263
LIST_MODE_ALLOWED_OPTIONS = {"--dataset", "--help", "-h", "--list"}


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite positive float") from exc
    if parsed <= 0.0 or not parsed < float("inf"):
        raise argparse.ArgumentTypeError("must be a finite positive float")
    return parsed


def _nonnegative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite non-negative float") from exc
    if parsed < 0.0 or not parsed < float("inf"):
        raise argparse.ArgumentTypeError("must be a finite non-negative float")
    return parsed


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--list", action="store_true", help="list catalog entries and exit")
    selectors = parser.add_mutually_exclusive_group()
    selectors.add_argument("--index", type=int)
    selectors.add_argument("--sequence")
    selectors.add_argument("--style")
    selectors.add_argument("--all", dest="play_all", action="store_true")
    parser.add_argument("--speed", type=_positive_float, default=1.0)
    parser.add_argument("--pause-between", type=_nonnegative_float, default=1.0)
    parser.add_argument("--repeat", type=_positive_int, default=1)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--substeps", type=_positive_int, default=1)
    parser.add_argument("--origin", choices=("local", "recorded"), default="local")
    parser.add_argument("--start-frame", type=_nonnegative_int, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=_positive_int, default=None)
    parser.add_argument("--no-realtime", action="store_false", dest="realtime", default=True)
    return parser


def _list_mode_conflicts(arguments: Sequence[str]) -> list[str]:
    conflicts: list[str] = []
    for argument in arguments:
        if not argument.startswith("--"):
            continue
        option = argument.split("=", 1)[0]
        if option not in LIST_MODE_ALLOWED_OPTIONS and option not in conflicts:
            conflicts.append(option)
    return conflicts


@dataclass
class PlaybackControls:
    """Thread-safe requests populated by the passive viewer keyboard callback."""

    paused: bool = False
    stopped: bool = False

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._next_requested = False
        self._previous_requested = False
        self._restart_requested = False

    def key_callback(self, key: int) -> None:
        key = int(key)
        with self._lock:
            if key == KEY_SPACE:
                self.paused = not self.paused
            elif key in (ord("n"), ord("N"), KEY_RIGHT):
                self._next_requested = True
            elif key in (ord("p"), ord("P"), KEY_LEFT):
                self._previous_requested = True
            elif key in (ord("r"), ord("R")):
                self._restart_requested = True
            elif key == KEY_ESCAPE:
                self.stopped = True

    def consume_navigation(self) -> str | None:
        with self._lock:
            if self._next_requested:
                self._next_requested = False
                self._previous_requested = False
                return "next"
            if self._previous_requested:
                self._previous_requested = False
                return "previous"
            if self._restart_requested:
                self._restart_requested = False
                return "restart"
            return None

    def is_paused(self) -> bool:
        with self._lock:
            return self.paused

    def is_stopped(self) -> bool:
        with self._lock:
            return self.stopped


@dataclass(frozen=True)
class PreparedMotion:
    entry: MotionEntry
    motion: ReplayMotion
    start_frame: int


def _print_entry(entry: MotionEntry) -> None:
    print(
        f"{entry.index:2d} style={entry.style} frames={entry.frames} "
        f"duration_s={entry.duration_s:.6f} name={entry.name}",
        flush=True,
    )


def _print_sequence_metadata(entry: MotionEntry) -> None:
    print(
        f"GOGO_A1_MPC_AMP_MUJOCO_SEQUENCE index={entry.index} style={entry.style} "
        f"frames={entry.frames} duration_s={entry.duration_s:.6f} name={entry.name}",
        flush=True,
    )


def _manifest_joint_order(manifest_path: Path) -> tuple[str, ...]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = payload.get("joint_order")
    if not isinstance(names, list) or tuple(names) != tuple(AMP_JOINT_ORDER):
        raise ValueError("manifest joint_order does not match the A1 AMP joint order")
    return tuple(str(name) for name in names)


def _load_motion(manifest_path: Path, entry: MotionEntry) -> ReplayMotion:
    motion = load_replay_motion(manifest_path, sequence=entry.name)
    if int(motion.joint_pos.shape[0]) != entry.frames:
        raise ValueError(
            f"motion {entry.name!r} declares {entry.frames} frames but contains "
            f"{motion.joint_pos.shape[0]}"
        )
    return motion


def _validate_motion_for_playback(entry: MotionEntry, motion: ReplayMotion) -> None:
    frame_count = entry.frames
    joint_count = len(AMP_JOINT_ORDER)
    expected_shapes = {
        "amp_state": (frame_count, 31),
        "amp_transition": (frame_count - 1, 62),
        "time_s": (frame_count,),
        "joint_pos": (frame_count, joint_count),
        "joint_vel": (frame_count, joint_count),
        "root_pos": (frame_count, 3),
        "root_quat_xyzw": (frame_count, 4),
        "base_lin_vel": (frame_count, 3),
        "base_ang_vel": (frame_count, 3),
        "base_height": (frame_count,),
        "foot_pos_body": (frame_count, 4, 3),
        "foot_vel_body": (frame_count, 4, 3),
        "foot_contact": (frame_count, 4),
        "command_b": (frame_count, 3),
        "torque": (frame_count, joint_count),
    }
    if motion.name != entry.name or motion.style != entry.style:
        raise ValueError(
            f"motion metadata mismatch for {entry.name!r}: "
            f"loaded name={motion.name!r}, style={motion.style!r}"
        )
    if not np.isfinite(float(motion.fps)) or float(motion.fps) <= 0.0:
        raise ValueError(f"motion {entry.name!r} has invalid fps {motion.fps!r}")
    for field, expected_shape in expected_shapes.items():
        value = np.asarray(getattr(motion, field))
        if value.shape != expected_shape:
            raise ValueError(
                f"motion {entry.name!r} field {field} expected {expected_shape}, got {value.shape}"
            )
        if not np.isfinite(value).all():
            raise ValueError(f"motion {entry.name!r} field {field} contains non-finite values")
    gait_name = np.asarray(motion.gait_name)
    if gait_name.shape != (frame_count,):
        raise ValueError(
            f"motion {entry.name!r} field gait_name expected {(frame_count,)}, got {gait_name.shape}"
        )
    if not np.all(np.diff(np.asarray(motion.time_s, dtype=np.float64)) > 0.0):
        raise ValueError(f"motion {entry.name!r} timestamps are not strictly increasing")
    quaternion_norms = np.linalg.norm(
        np.asarray(motion.root_quat_xyzw, dtype=np.float64), axis=1
    )
    if not np.allclose(quaternion_norms, 1.0, atol=1.0e-5):
        raise ValueError(f"motion {entry.name!r} root quaternions are not normalized")


def _prepare_motions(
    manifest_path: Path,
    entries: Sequence[MotionEntry],
    start_frame: int | None,
) -> tuple[PreparedMotion, ...]:
    if not entries:
        raise ValueError("no motions were selected for playback")
    if start_frame is not None and len(entries) != 1:
        raise ValueError("--start-frame is allowed only when exactly one motion is selected")
    prepared: list[PreparedMotion] = []
    for entry in entries:
        motion = _load_motion(manifest_path, entry)
        _validate_motion_for_playback(entry, motion)
        motion_start_frame = int(start_frame) if start_frame is not None else 0
        if motion_start_frame >= entry.frames:
            raise ValueError(
                f"--start-frame {motion_start_frame} is outside motion {entry.name!r} "
                f"with {entry.frames} frames"
            )
        prepared.append(
            PreparedMotion(
                entry=entry,
                motion=motion,
                start_frame=motion_start_frame,
            )
        )
    return tuple(prepared)


def _frame_specs(motion: ReplayMotion, start_frame: int, substeps: int) -> Iterator[tuple[int, int, float]]:
    frame_count = int(motion.joint_pos.shape[0])
    for lower in range(start_frame, frame_count - 1):
        for step in range(substeps):
            yield lower, lower + 1, float(step) / float(substeps)
    yield frame_count - 1, frame_count - 1, 0.0


def _apply_for_display(
    mujoco,
    model,
    data,
    binding,
    state: RecordedState,
    viewer_handle,
) -> None:
    if viewer_handle is None:
        apply_recorded_state(mujoco, model, data, binding, state)
        return
    with viewer_handle.lock():
        apply_recorded_state(mujoco, model, data, binding, state)
        viewer_handle.cam.lookat[:] = data.qpos[binding.root_qpos_address : binding.root_qpos_address + 3]
    viewer_handle.sync()


def _wait_while_paused(controls: PlaybackControls, viewer_handle) -> bool:
    while controls.is_paused() and not controls.is_stopped():
        if viewer_handle is not None and not viewer_handle.is_running():
            return False
        time.sleep(0.01)
    return not controls.is_stopped()


def _play(
    args: argparse.Namespace,
    manifest_path: Path,
    prepared_motions: Sequence[PreparedMotion],
) -> tuple[int, int]:
    import mujoco

    if args.model is None:
        raise ValueError("--model is required for playback unless --list is used")
    if not args.model.is_file():
        raise FileNotFoundError(f"MuJoCo model file does not exist: {args.model}")
    joint_names = _manifest_joint_order(manifest_path)
    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    binding = build_mujoco_binding(mujoco, model, joint_names)
    controls = PlaybackControls()
    viewer_handle = None
    try:
        if not args.headless:
            from mujoco import viewer

            viewer_handle = viewer.launch_passive(model, data, key_callback=controls.key_callback)
            viewer_handle.cam.distance = 3.0
            viewer_handle.cam.azimuth = 135.0
            viewer_handle.cam.elevation = -20.0

        sequence_position = 0
        repeat_position = 0
        displayed_frames = 0
        completed_sequences = 0
        current = prepared_motions[sequence_position]
        current_entry = current.entry
        current_motion = current.motion
        frame_iterator = iter(
            _frame_specs(current_motion, current.start_frame, args.substeps)
        )
        _print_sequence_metadata(current_entry)

        while not controls.is_stopped():
            if viewer_handle is not None and not viewer_handle.is_running():
                break
            if not _wait_while_paused(controls, viewer_handle):
                break

            navigation = controls.consume_navigation()
            if navigation is not None:
                if navigation == "restart":
                    frame_iterator = iter(
                        _frame_specs(current_motion, current.start_frame, args.substeps)
                    )
                    continue
                if navigation == "next":
                    sequence_position = (sequence_position + 1) % len(prepared_motions)
                else:
                    sequence_position = (sequence_position - 1) % len(prepared_motions)
                current = prepared_motions[sequence_position]
                current_entry = current.entry
                current_motion = current.motion
                frame_iterator = iter(
                    _frame_specs(current_motion, current.start_frame, args.substeps)
                )
                _print_sequence_metadata(current_entry)
                continue

            try:
                lower, upper, alpha = next(frame_iterator)
            except StopIteration:
                is_last_in_set = sequence_position == len(prepared_motions) - 1
                if is_last_in_set:
                    if args.loop:
                        sequence_position = 0
                    elif repeat_position + 1 < args.repeat:
                        repeat_position += 1
                        sequence_position = 0
                    else:
                        break
                else:
                    sequence_position += 1
                if args.realtime and args.pause_between > 0.0:
                    time.sleep(args.pause_between)
                current = prepared_motions[sequence_position]
                current_entry = current.entry
                current_motion = current.motion
                frame_iterator = iter(
                    _frame_specs(
                        current_motion,
                        current.start_frame,
                        args.substeps,
                    )
                )
                _print_sequence_metadata(current_entry)
                continue

            state = interpolate_motion_state(
                current_motion,
                lower,
                upper,
                alpha,
                origin=args.origin,
            )
            _apply_for_display(mujoco, model, data, binding, state, viewer_handle)
            displayed_frames += 1
            if lower == upper == current_motion.joint_pos.shape[0] - 1:
                completed_sequences += 1
            if args.max_frames is not None and displayed_frames >= args.max_frames:
                break
            if args.realtime:
                time.sleep(1.0 / (float(current_motion.fps) * float(args.substeps) * float(args.speed)))
    finally:
        if viewer_handle is not None:
            viewer_handle.close()
    return displayed_frames, completed_sequences


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--list" in arguments and not any(option in arguments for option in ("--help", "-h")):
        conflicts = _list_mode_conflicts(arguments)
        if conflicts:
            parser.error(
                "--list may only be combined with --dataset (or --help); "
                f"conflicting options: {', '.join(conflicts)}"
            )
    args = parser.parse_args(arguments)
    if args.list:
        conflicts = _list_mode_conflicts(arguments)
        if conflicts:
            parser.error(
                "--list may only be combined with --dataset (or --help); "
                f"conflicting options: {', '.join(conflicts)}"
            )
    if args.loop and args.repeat != 1:
        parser.error("--loop cannot be combined with --repeat values other than 1")

    try:
        manifest_path = resolve_manifest_path(args.dataset)
        catalog = load_motion_catalog(manifest_path)
        if args.list:
            for entry in catalog:
                _print_entry(entry)
            return 0
        entries = select_motion_entries(
            catalog,
            index=args.index,
            sequence=args.sequence,
            style=args.style,
            play_all=args.play_all,
        )
        if args.start_frame is not None and len(entries) != 1:
            parser.error("--start-frame is allowed only when exactly one motion is selected")
        if args.model is None:
            parser.error("--model is required for playback unless --list is used")
        prepared_motions = _prepare_motions(
            manifest_path,
            entries,
            args.start_frame,
        )
        displayed_frames, completed_sequences = _play(
            args,
            manifest_path,
            prepared_motions,
        )
    except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(
        f"GOGO_A1_MPC_AMP_MUJOCO_DONE displayed_frames={displayed_frames} "
        f"completed_sequences={completed_sequences}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
