# A1 AMP MuJoCo Kinematic Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a command-line MuJoCo player that writes recorded A1 AMP states directly into one Unitree A1 model and can play one sequence, one style, or all 46 sequences in manifest order.

**Architecture:** Put manifest selection, interpolation, quaternion conversion, and MuJoCo state binding in a focused `gogo_learn.dreamwaq.mpc_amp_mujoco` module. Keep the executable in `training/play_a1_mpc_amp_mujoco.py`, importing MuJoCo only for actual playback so catalog listing remains lightweight. Reuse `load_replay_motion()` for NPZ validation and use `mj_forward()` only, never `mj_step()`.

**Tech Stack:** Python 3, NumPy, MuJoCo 3.x Python bindings, `unittest`, existing `gogo_learn.dreamwaq.mpc_amp_replay` loader.

---

## File Structure

- Create `gogo_learn/dreamwaq/mpc_amp_mujoco.py`: catalog parsing and selection, numeric validation, interpolation, quaternion/vector transforms, MuJoCo binding, and state writes.
- Create `training/play_a1_mpc_amp_mujoco.py`: CLI parsing, viewer controls, sequence scheduling, camera tracking, timing, list output, and headless execution.
- Create `tests/test_mpc_amp_mujoco_replay.py`: pure helper tests, real-model mapping test when assets exist, and subprocess smoke tests.
- Modify `docs/dreamwaq_amp_a1_mpc_dataset_reference.md`: document dependencies, selectors, playback parameters, and ready-to-run PowerShell commands.

### Task 1: Manifest Catalog and Motion Selection

**Files:**
- Create: `gogo_learn/dreamwaq/mpc_amp_mujoco.py`
- Create: `tests/test_mpc_amp_mujoco_replay.py`

- [ ] **Step 1: Write failing catalog and selection tests**

Add tests using a temporary manifest with three records:

```python
from gogo_learn.dreamwaq.mpc_amp_mujoco import (
    load_motion_catalog,
    resolve_manifest_path,
    select_motion_entries,
)


def test_catalog_preserves_manifest_order_and_one_based_indices(self):
    catalog = load_motion_catalog(self.manifest_path)
    self.assertEqual([entry.index for entry in catalog], [1, 2, 3])
    self.assertEqual([entry.name for entry in catalog], ["walk_a", "turn_a", "walk_b"])


def test_selects_index_style_all_and_unique_partial_name(self):
    catalog = load_motion_catalog(self.manifest_path)
    self.assertEqual(select_motion_entries(catalog, index=2)[0].name, "turn_a")
    self.assertEqual([x.name for x in select_motion_entries(catalog, style="walk")], ["walk_a", "walk_b"])
    self.assertEqual([x.name for x in select_motion_entries(catalog, play_all=True)], ["walk_a", "turn_a", "walk_b"])
    self.assertEqual(select_motion_entries(catalog, sequence="turn")[0].name, "turn_a")


def test_rejects_ambiguous_or_missing_partial_name(self):
    catalog = load_motion_catalog(self.manifest_path)
    with self.assertRaisesRegex(ValueError, "ambiguous"):
        select_motion_entries(catalog, sequence="walk")
    with self.assertRaisesRegex(ValueError, "not found"):
        select_motion_entries(catalog, sequence="missing")
```

- [ ] **Step 2: Run the tests and verify RED**

Run:

```powershell
& "C:\Users\22319\anaconda3\python.exe" -m unittest tests.test_mpc_amp_mujoco_replay -v
```

Expected: import failure because `gogo_learn.dreamwaq.mpc_amp_mujoco` does not exist.

- [ ] **Step 3: Implement the catalog API**

Implement these public contracts:

```python
@dataclass(frozen=True)
class MotionEntry:
    index: int
    name: str
    style: str
    output: str
    frames: int
    duration_s: float


def resolve_manifest_path(dataset: str | Path) -> Path:
    """Accept either a dataset directory or manifest.json and return an absolute manifest path."""


def load_motion_catalog(dataset: str | Path) -> list[MotionEntry]:
    """Validate schema gogo_a1_pace_amp/v3 and preserve manifest motion order."""


def select_motion_entries(
    catalog: Sequence[MotionEntry],
    *,
    index: int | None = None,
    sequence: str | None = None,
    style: str | None = None,
    play_all: bool = False,
) -> list[MotionEntry]:
    """Apply exactly one selector, defaulting to the first catalog entry."""
```

Exact names take precedence over partial names. Partial matching checks both full substring and suffix. Reject empty catalogs, index values outside `1..len(catalog)`, unknown styles, ambiguous partial matches, and multiple active selectors.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run the same `unittest` command. Expected: all Task 1 tests pass.

- [ ] **Step 5: Commit Task 1**

```powershell
git add gogo_learn/dreamwaq/mpc_amp_mujoco.py tests/test_mpc_amp_mujoco_replay.py
git commit -m "feat: add A1 AMP MuJoCo motion selection"
```

### Task 2: Recorded-State Interpolation and MuJoCo Binding

**Files:**
- Modify: `gogo_learn/dreamwaq/mpc_amp_mujoco.py`
- Modify: `tests/test_mpc_amp_mujoco_replay.py`

- [ ] **Step 1: Write failing pose and binding tests**

Add tests for quaternion order, local origin, body-to-world velocity rotation, normalized SLERP, and the real Menagerie A1 model:

```python
def test_xyzw_to_wxyz_and_local_origin(self):
    np.testing.assert_allclose(xyzw_to_wxyz(np.array([0.1, 0.2, 0.3, 0.9])), [0.9, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(localize_root_position(np.array([3.0, 4.0, 0.3]), np.array([2.5, 3.5, 0.3])), [0.5, 0.5, 0.3])


def test_apply_recorded_state_maps_all_a1_joints_by_name(self):
    model = mujoco.MjModel.from_xml_path(str(self.a1_scene))
    data = mujoco.MjData(model)
    binding = build_mujoco_binding(mujoco, model, AMP_JOINT_ORDER)
    apply_recorded_state(mujoco, model, data, binding, state)
    self.assertTrue(np.isfinite(data.qpos).all())
    for name, expected in zip(AMP_JOINT_ORDER, state.joint_pos):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        self.assertAlmostEqual(data.qpos[model.jnt_qposadr[joint_id]], expected)
```

Skip only the real-model test when the checked local model path is absent or the `mujoco` module is unavailable.

- [ ] **Step 2: Run tests and verify RED**

Expected: failures because transform, interpolation, binding, and state-write APIs are undefined.

- [ ] **Step 3: Implement numeric and binding helpers**

Add:

```python
@dataclass(frozen=True)
class RecordedState:
    time_s: float
    root_pos: np.ndarray
    root_quat_xyzw: np.ndarray
    base_lin_vel_body: np.ndarray
    base_ang_vel_body: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray


@dataclass(frozen=True)
class MujocoBinding:
    root_qpos_address: int
    root_dof_address: int
    joint_qpos_addresses: np.ndarray
    joint_dof_addresses: np.ndarray


def _normalized_xyzw(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError("quaternion must be a finite four-vector")
    norm = float(np.linalg.norm(value))
    if norm <= 1.0e-12:
        raise ValueError("quaternion norm must be positive")
    return value / norm


def xyzw_to_wxyz(quaternion: np.ndarray) -> np.ndarray:
    value = _normalized_xyzw(quaternion)
    return value[[3, 0, 1, 2]]


def quaternion_slerp_xyzw(first: np.ndarray, second: np.ndarray, alpha: float) -> np.ndarray:
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be within [0, 1]")
    q0 = _normalized_xyzw(first)
    q1 = _normalized_xyzw(second)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return _normalized_xyzw(q0 + float(alpha) * (q1 - q0))
    theta = float(np.arccos(dot))
    scale = np.sin(theta)
    return (
        np.sin((1.0 - float(alpha)) * theta) / scale * q0
        + np.sin(float(alpha) * theta) / scale * q1
    )


def rotate_vector_xyzw(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    quat = _normalized_xyzw(quaternion)
    vec = np.asarray(vector, dtype=np.float64)
    if vec.shape != (3,) or not np.isfinite(vec).all():
        raise ValueError("vector must be a finite three-vector")
    cross = np.cross(quat[:3], vec)
    return vec + 2.0 * quat[3] * cross + 2.0 * np.cross(quat[:3], cross)


def localize_root_position(position: np.ndarray, initial_position: np.ndarray) -> np.ndarray:
    localized = np.asarray(position, dtype=np.float64).copy()
    initial = np.asarray(initial_position, dtype=np.float64)
    if localized.shape != (3,) or initial.shape != (3,):
        raise ValueError("root positions must be three-vectors")
    localized[:2] -= initial[:2]
    return localized


def interpolate_motion_state(
    motion: ReplayMotion,
    lower: int,
    upper: int,
    alpha: float,
    *,
    origin: str,
) -> RecordedState:
    if origin not in {"local", "recorded"}:
        raise ValueError("origin must be 'local' or 'recorded'")
    frame_count = int(motion.joint_pos.shape[0])
    if not (0 <= lower < frame_count and 0 <= upper < frame_count):
        raise IndexError("interpolation frame is outside the motion")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be within [0, 1]")

    def blend(values: np.ndarray) -> np.ndarray:
        return (1.0 - float(alpha)) * values[lower] + float(alpha) * values[upper]

    root_pos = blend(motion.root_pos)
    if origin == "local":
        root_pos = localize_root_position(root_pos, motion.root_pos[0])
    return RecordedState(
        time_s=float((1.0 - alpha) * motion.time_s[lower] + alpha * motion.time_s[upper]),
        root_pos=root_pos,
        root_quat_xyzw=quaternion_slerp_xyzw(
            motion.root_quat_xyzw[lower], motion.root_quat_xyzw[upper], alpha
        ),
        base_lin_vel_body=blend(motion.base_lin_vel),
        base_ang_vel_body=blend(motion.base_ang_vel),
        joint_pos=blend(motion.joint_pos),
        joint_vel=blend(motion.joint_vel),
    )


def build_mujoco_binding(mujoco, model, joint_names: Sequence[str]) -> MujocoBinding:
    if len(set(joint_names)) != len(joint_names):
        raise ValueError("recorded joint names must be unique")
    free_ids = np.flatnonzero(model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
    if free_ids.size != 1:
        raise ValueError("MuJoCo model must contain exactly one free joint")
    joint_ids = []
    for name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
        if joint_id < 0:
            raise ValueError(f"MuJoCo model is missing recorded joint {name!r}")
        joint_ids.append(joint_id)
    free_id = int(free_ids[0])
    return MujocoBinding(
        root_qpos_address=int(model.jnt_qposadr[free_id]),
        root_dof_address=int(model.jnt_dofadr[free_id]),
        joint_qpos_addresses=np.asarray([model.jnt_qposadr[i] for i in joint_ids], dtype=np.int64),
        joint_dof_addresses=np.asarray([model.jnt_dofadr[i] for i in joint_ids], dtype=np.int64),
    )


def apply_recorded_state(mujoco, model, data, binding: MujocoBinding, state: RecordedState) -> None:
    root_qpos = binding.root_qpos_address
    root_dof = binding.root_dof_address
    data.qpos[root_qpos : root_qpos + 3] = state.root_pos
    data.qpos[root_qpos + 3 : root_qpos + 7] = xyzw_to_wxyz(state.root_quat_xyzw)
    data.qvel[root_dof : root_dof + 3] = rotate_vector_xyzw(
        state.root_quat_xyzw, state.base_lin_vel_body
    )
    data.qvel[root_dof + 3 : root_dof + 6] = rotate_vector_xyzw(
        state.root_quat_xyzw, state.base_ang_vel_body
    )
    data.qpos[binding.joint_qpos_addresses] = state.joint_pos
    data.qvel[binding.joint_dof_addresses] = state.joint_vel
    data.time = state.time_s
    mujoco.mj_forward(model, data)
```

`build_mujoco_binding()` must locate exactly one free joint, map every joint by name, and reject duplicate or missing names. `apply_recorded_state()` writes free-joint translation/quaternion, rotates body-frame base velocities into world frame, writes joint positions/velocities, normalizes the quaternion, sets `data.time`, and calls only `mujoco.mj_forward(model, data)`.

- [ ] **Step 4: Run tests and verify GREEN**

Run the focused unittest module. Expected: pure numeric and real-model tests pass.

- [ ] **Step 5: Commit Task 2**

```powershell
git add gogo_learn/dreamwaq/mpc_amp_mujoco.py tests/test_mpc_amp_mujoco_replay.py
git commit -m "feat: map A1 AMP states into MuJoCo"
```

### Task 3: CLI, Sequential Playback, and Viewer Controls

**Files:**
- Create: `training/play_a1_mpc_amp_mujoco.py`
- Modify: `tests/test_mpc_amp_mujoco_replay.py`

- [ ] **Step 1: Write failing parser and subprocess tests**

Test the script as a subprocess so argument parsing and exit codes are real:

```python
def test_list_prints_one_based_catalog_without_loading_mujoco(self):
    result = subprocess.run(
        [sys.executable, str(self.player), "--dataset", str(self.dataset), "--list"],
        text=True, capture_output=True, check=False,
    )
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertIn("1", result.stdout)
    self.assertIn("walk_a", result.stdout)


def test_headless_all_stops_at_max_frames(self):
    result = subprocess.run(
        [sys.executable, str(self.player), "--dataset", str(self.real_dataset),
         "--model", str(self.a1_scene), "--all", "--headless",
         "--max-frames", "8", "--no-realtime"],
        text=True, capture_output=True, check=False,
    )
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertIn("displayed_frames=8", result.stdout)
```

Also cover mutually exclusive selectors, invalid numeric values, multi-motion `--start-frame`, and `--loop` with `--repeat 2`.

- [ ] **Step 2: Run tests and verify RED**

Expected: subprocess failure because `training/play_a1_mpc_amp_mujoco.py` does not exist.

- [ ] **Step 3: Implement the CLI and playback scheduler**

The parser must expose the exact design arguments. Use an argparse mutually-exclusive selector group for `--index`, `--sequence`, `--style`, and `--all`. `--list` may be combined only with dataset selection and exits before importing MuJoCo.

Implement a `PlaybackControls` object whose key callback handles Space, N/Right, P/Left, R, and Escape. Run one model/data/viewer for the complete selected set. For every adjacent recorded frame, display `substeps` interpolated states; display the final recorded frame once. Sleep for `1 / (fps * substeps * speed)` only when realtime is enabled. Headless mode never creates a renderer or viewer.

At sequence boundaries, retain the final state for `pause_between` only in realtime mode, then load the next `ReplayMotion`, reset its local origin, print its metadata, and continue on the same `MjData`. Track the camera look-at from `data.qpos[root_address:root_address + 3]`. Respect next/previous/restart requests between displayed frames.

On normal completion print:

```text
GOGO_A1_MPC_AMP_MUJOCO_DONE displayed_frames=<N> completed_sequences=<N>
```

- [ ] **Step 4: Run focused tests and verify GREEN**

Run:

```powershell
& "C:\Users\22319\anaconda3\python.exe" -m unittest tests.test_mpc_amp_mujoco_replay -v
```

Expected: all selection, mapping, parser, and bounded headless tests pass.

- [ ] **Step 5: Commit Task 3**

```powershell
git add training/play_a1_mpc_amp_mujoco.py tests/test_mpc_amp_mujoco_replay.py
git commit -m "feat: add sequential A1 AMP MuJoCo player"
```

### Task 4: Usage Documentation and End-to-End Verification

**Files:**
- Modify: `docs/dreamwaq_amp_a1_mpc_dataset_reference.md`

- [ ] **Step 1: Add the MuJoCo replay commands**

Document the Python interpreter containing MuJoCo, approved dataset path, local A1 model path, selectors, timing options, origin mode, keyboard controls, and these commands:

```powershell
$repo = "C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn"
$python = "C:\Users\22319\anaconda3\python.exe"
$dataset = "$repo\data\amp\a1_pace_mpc_v3_actual_merged_state_transitions_20260912"
$model = "D:\A1_DreamWaq\My_unitree_go2_gym\third_party\mujoco_mpc\build\_deps\menagerie-src\unitree_a1\scene.xml"

Set-Location $repo
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --list
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --index 1
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --sequence transition_forward_to_backward
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --style forward_medium
& $python training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --all --pause-between 0.5
```

- [ ] **Step 2: Run the complete verification matrix**

```powershell
& "C:\Users\22319\anaconda3\python.exe" -m unittest tests.test_mpc_amp_mujoco_replay -v
& "C:\Users\22319\anaconda3\python.exe" training\play_a1_mpc_amp_mujoco.py --dataset $dataset --list
& "C:\Users\22319\anaconda3\python.exe" training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --index 1 --headless --max-frames 10 --no-realtime
& "C:\Users\22319\anaconda3\python.exe" training\play_a1_mpc_amp_mujoco.py --dataset $dataset --model $model --all --headless --max-frames 100 --no-realtime
& "C:\Users\22319\anaconda3\python.exe" -m compileall gogo_learn\dreamwaq\mpc_amp_mujoco.py training\play_a1_mpc_amp_mujoco.py
```

Expected: tests pass, list shows 46 records, both smoke runs print the completion marker with the requested frame count, and compilation succeeds.

- [ ] **Step 3: Commit Task 4**

```powershell
git add docs/dreamwaq_amp_a1_mpc_dataset_reference.md
git commit -m "docs: add A1 AMP MuJoCo replay commands"
```

## Final Acceptance

- `--list` works without importing MuJoCo or requiring a model.
- `--index`, exact/partial `--sequence`, `--style`, and `--all` select the expected manifest-ordered motions.
- `--all` reuses one A1 and one viewer for all 46 sequences.
- Playback writes recorded states and calls `mj_forward()` only; production code contains no `mj_step()` call.
- `--substeps 1` displays each source frame exactly once at 50 Hz before speed scaling.
- Headless bounded playback succeeds with the approved dataset and the local Menagerie A1 model.
- Documentation contains commands the user can run directly from PowerShell.
