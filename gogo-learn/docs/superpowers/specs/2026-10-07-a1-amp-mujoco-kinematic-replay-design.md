# A1 AMP MuJoCo Kinematic Replay Design

Date: 2026-10-07

## Goal

Add a standalone MuJoCo viewer for the approved A1 AMP dataset. The viewer
must display recorded states directly, without running a controller or using
MuJoCo dynamics to reconstruct the motion. It must support selecting one
motion, all motions in one style, or all 46 motions sequentially on one A1.

## Scope

The implementation will add:

- `training/play_a1_mpc_amp_mujoco.py` as the command-line entry point.
- Pure selection and pose-mapping helpers that can be unit tested without a
  visible MuJoCo window.
- Tests for selector behavior, manifest ordering, joint-name mapping, root
  quaternion conversion, and headless playback termination.

The implementation will not:

- Apply recorded torque or rerun the original Gazebo dynamics.
- Modify the dataset or produce converted motion files.
- Spawn several robots simultaneously.
- Add style matching or AMP training behavior.

## Runtime Inputs

The player accepts a dataset directory or `manifest.json` and a Unitree A1
MuJoCo `scene.xml`. The recommended local model is:

```text
D:\A1_DreamWaq\My_unitree_go2_gym\third_party\mujoco_mpc\build\_deps\menagerie-src\unitree_a1\scene.xml
```

The approved dataset is the default when it exists relative to the repository:

```text
data/amp/a1_pace_mpc_v3_actual_merged_state_transitions_20260912
```

## Motion Selection

Exactly one selector may be supplied:

- `--index N`: play one motion using a human-facing one-based index.
- `--sequence NAME`: play one exact manifest motion name. A unique suffix or
  substring may also be accepted to avoid requiring the long merged prefix.
- `--style STYLE`: play every manifest motion assigned to that style, keeping
  manifest order.
- `--all`: play every manifest motion in manifest order.

With no selector, the first manifest motion is played. `--list` prints the
one-based index, style, frame count, duration, and full motion name, then exits.
Ambiguous partial sequence names are rejected with the matching names shown.

## Playback Semantics

For each recorded frame, the player writes:

- `root_pos` into the floating-base translation.
- `root_quat_xyzw`, converted to MuJoCo `wxyz`, into the floating-base
  quaternion.
- `joint_pos` into hinge `qpos` using joint names rather than raw indices.
- Base body-frame linear and angular velocity, rotated into the world frame,
  and recorded `joint_vel` into `qvel`.

The player calls `mujoco.mj_forward()` and never calls `mujoco.mj_step()` for
motion advancement. Gravity, contacts, and actuators therefore cannot change
the recorded pose. `--substeps 1` is the exact recorded 50 Hz mode. Larger
substep values interpolate translation and joint values linearly and use
quaternion SLERP for smoother display.

`--origin local` is the default. It subtracts each sequence's initial world X
and Y so that every new sequence starts near the viewer origin while preserving
relative displacement and recorded orientation. `--origin recorded` preserves
the source world position exactly.

## Sequential Playback

One MuJoCo model and one viewer remain open for the entire run. At a sequence
boundary the player:

1. Holds the final frame for `--pause-between` seconds.
2. Prints the next sequence index, name, style, frame count, command summary,
   and duration.
3. Writes the first frame of the next sequence into the same A1.
4. Recenters the tracking camera on the robot.

`--repeat N` repeats the selected ordered set N times. `--loop` repeats it
indefinitely and is mutually exclusive with `--repeat` values other than one.

## Command-Line Interface

```text
--dataset PATH          Dataset directory or manifest.json.
--model PATH            Unitree A1 MuJoCo scene.xml.
--list                  Print available motions and exit.
--index N               Select one one-based manifest index.
--sequence NAME         Select one exact or unique partial name.
--style STYLE           Select all motions with this style.
--all                   Select all manifest motions.
--speed FLOAT           Positive wall-clock playback multiplier; default 1.0.
--pause-between FLOAT   Non-negative boundary pause; default 1.0 seconds.
--repeat N              Positive finite repeat count; default 1.
--loop                   Repeat until the window closes or Escape is pressed.
--substeps N            Positive interpolation steps per source frame; default 1.
--origin local|recorded Root translation handling; default local.
--start-frame N         Zero-based first frame for a single selected motion.
--headless               Run without a viewer for validation or automation.
--max-frames N          Stop after N displayed frames, mainly for smoke tests.
--no-realtime            Do not sleep to match wall time.
```

Selectors are mutually exclusive. `--start-frame` is rejected for selections
containing more than one motion.

## Viewer Controls

The passive MuJoCo viewer will add these keys:

- `Space`: pause or resume playback.
- `N` or Right Arrow: move to the next selected sequence.
- `P` or Left Arrow: move to the previous selected sequence.
- `R`: restart the current sequence.
- `Escape`: stop playback and close cleanly.

The camera follows the current root position unless the user disables tracking
with a future code change; no separate camera option is required in this scope.

## Errors

The player fails before opening the viewer when:

- The manifest schema or required replay fields are invalid.
- The model file cannot be loaded.
- A recorded joint name is absent from the MuJoCo model.
- The model has no floating free joint.
- Selection arguments are invalid or select no motions.
- Speed, pause, repeat, substep, start-frame, or max-frame values are invalid.

Error messages include the offending value and available alternatives where
useful.

## Testing

Unit tests will cover:

- One-based index selection and bounds.
- Exact, unique partial, ambiguous, and missing sequence names.
- Style and all-motion selection preserving manifest order.
- Mutual exclusion and numeric argument validation.
- Dataset `xyzw` to MuJoCo `wxyz` conversion.
- Joint-name mapping for the Menagerie Unitree A1 model.
- Local-origin translation behavior.
- A short `--headless --max-frames` run against the real approved dataset and
  local Unitree A1 model when those assets are available.

The final verification will run the focused tests, display `--list`, run one
headless sequence, and run a bounded headless `--all` smoke test.

