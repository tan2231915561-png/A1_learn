# DreamWaQ PACE Baseline Port Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reproduce the remote manifest-bound DreamWaQ + official PACE baseline on Windows, load and continue the full `model_998.pt` checkpoint, and establish a verified foundation for later AMP integration.

**Architecture:** Port only the four foundational combined tasks (`FlatStart`, `Forward`, `MidRough`, `RoughGeo`) instead of overwriting the local repository with the remote experimental worktree. Keep the existing DreamWaQ implementation and add a separate manifest-bound official PACE loader so existing Windows PACE tasks continue to work. Use the frozen remote snapshot and exact run YAML as authority; AMP is explicitly out of scope until this baseline passes.

**Tech Stack:** Windows 11, Python 3.11, PyTorch 2.7 CUDA 12.8, Isaac Sim 5.1, Isaac Lab 0.54.4, frozen remote `rsl-rl-lib==3.0.1`, official `pace_sim2real` `PaceDCMotor`, unittest/pytest, TensorBoard.

---

## Authoritative Inputs

Snapshot root:

```text
D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot
```

Snapshot archive SHA-256:

```text
d4fe9b042884a9de972ded2c408b0f972e55dabad1294b7a72757cbe59befab2
```

PACE contract:

```text
repository root: snapshot\pace-sim2real
manifest: logs\pace\a1\26_08_13_14-55-03\a1_pace_fit_manifest.posthoc.json
manifest SHA-256: 2cc635eec142e3a1b209906e2cb8bb4cbd0024faef80299a370de89def36aed8
mean: logs\pace\a1\26_08_13_14-55-03\mean_199.pt
mean SHA-256: b2a0b709ffa74ff745d58e43034deaa7692458eacb20a1524cc7cb7ba9b41287
runtime actuator: pace_sim2real.utils.pace_actuator:PaceDCMotor
physics dt: 0.002 s
control decimation: 10
policy dt: 0.02 s
Kp/Kd: 25/2
fitted delay: 4 physics steps, internal to PaceDCMotor
```

Training checkpoint:

```text
snapshot\IsaacLab\logs\rsl_rl\a1_pace_dreamwaq_midrough_train\
2026-08-13_18-32-29_a1_pace_dreamwaq_midrough_from_flatstart_b2a0b709_2048e_500it\model_998.pt
SHA-256: e4d829c9b21ed35b662b09b05c74f4551860057a0cfc2cf8a186070df6938b18
```

Model contract:

```text
policy history: 5 x 45 = 225
CENet encoder output: 35
actor input: 45 current + 3 velocity + 16 context = 64
critic input: 235
actions: 12
checkpoint keys: model_state_dict, optimizer_state_dict, iter, infos
checkpoint iter: 998
```

Remote source evidence:

```text
branch: codex/a1-pace-training
base commit: 76073495b884833b3189271245bcffcefe9ee88f
pace_dreamwaq_env_cfg.py SHA-256: e79ac274e726c8c4820f829a7301b4d35a71b58cab85ef3f1ee100b4d9ecf84a
runner config SHA-256: d87634f960fb3e8e337455ddae5503e5c38ebb6c91967cb0d174b4200e1991c5
DreamWaQ model SHA-256: 1a4d890ef67faa7e00f4d2056fe91c0fd56fc6af1da114cbb27d84b108dbf4b1
```

RSL-RL runtime contract:

```text
runtime root: D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\runtime\rsl_rl_3_0_1
version: rsl-rl-lib 3.0.1
archive SHA-256: 969da1085b72dc148b77d14026fcfa38575489d6ce0ae9fce4a78309b9423ed8
required API: RolloutStorage.add_transitions
```

## File Map

Create:

- `gogo-learn/isaaclab_ext/a1_locomotion/pace_manifest_actuator_cfg.py`: strict manifest and mean loader for official PACE.
- `gogo-learn/isaaclab_ext/a1_locomotion/pace_dreamwaq_env_cfg.py`: minimal foundational combined environments.
- `gogo-learn/tests/test_a1_pace_dreamwaq_manifest.py`: pure artifact/manifest tests.
- `gogo-learn/tests/test_a1_pace_dreamwaq_env_cfg.py`: Isaac Lab config/runtime tests.
- `gogo-learn/training/validate_a1_pace_dreamwaq.py`: checkpoint, runtime, finite rollout, and resume validator.
- `run_windows_pace_dreamwaq_play.cmd`: model-998 GUI launcher.
- `run_windows_pace_dreamwaq_train.cmd`: controlled continuation launcher.

Modify:

- `gogo-learn/isaaclab_ext/a1_locomotion/__init__.py`: register eight train/play task IDs.
- `gogo-learn/isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py`: add four runner aliases.
- `gogo-learn/gogo_learn/dreamwaq/model.py`: port only remote NaN/action/std guards.

Do not modify:

- Existing `pace_actuator_cfg.py` and current Windows PACE checkpoints.
- `model_998.pt`, snapshot PACE artifacts, or remote source snapshot.
- AMP modules until this plan is accepted.

### Task 0: Verify The Frozen Snapshot

**Files:**

- Verify: `D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813`

- [x] **Step 1: Copy the remote source and evidence without overwriting A1_Base**

- [x] **Step 2: Verify archive, model, and PACE mean hashes**

Expected verified hashes are the three values in `Authoritative Inputs`; 163 files and 21,767,763 extracted bytes were observed.

### Task 1: Lock The PACE Artifact Contract

**Files:**

- Create: `gogo-learn/tests/test_a1_pace_dreamwaq_manifest.py`
- Create: `gogo-learn/isaaclab_ext/a1_locomotion/pace_manifest_actuator_cfg.py`

- [ ] **Step 1: Write failing artifact tests**

```python
from pathlib import Path
import unittest


class PaceDreamWaQManifestTest(unittest.TestCase):
    def test_snapshot_manifest_and_mean_are_exact(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_manifest_actuator_cfg import load_fitted_a1_evidence

        root = Path(r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\pace-sim2real")
        manifest = root / "logs/pace/a1/26_08_13_14-55-03/a1_pace_fit_manifest.posthoc.json"
        evidence = load_fitted_a1_evidence(manifest, pace_repository_root=root)
        self.assertEqual(evidence.fit_manifest_sha256, "2cc635eec142e3a1b209906e2cb8bb4cbd0024faef80299a370de89def36aed8")
        self.assertEqual(evidence.mean_sha256, "b2a0b709ffa74ff745d58e43034deaa7692458eacb20a1524cc7cb7ba9b41287")
        self.assertEqual(evidence.mean_path.name, "mean_199.pt")
        self.assertEqual(len(evidence.joint_order), 12)

    def test_windows_local_7120_mean_is_rejected(self) -> None:
        from isaaclab_ext.a1_locomotion.pace_manifest_actuator_cfg import load_fitted_a1_evidence

        root = Path(r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\pace-sim2real")
        wrong_manifest = Path(r"D:\NVIDIA\projects\A1_Base\a1_motor_id_flow_20260726_clean\results\fit\a1_pace_fit_manifest.posthoc.json")
        with self.assertRaises(ValueError):
            load_fitted_a1_evidence(wrong_manifest, pace_repository_root=root)
```

- [ ] **Step 2: Run tests and verify RED**

```powershell
Set-Location D:\NVIDIA\projects\A1_Base\gogo-learn
& D:\NVIDIA\env_isaaclab\Scripts\python.exe -m unittest tests.test_a1_pace_dreamwaq_manifest -v
```

Expected: import failure for missing `pace_manifest_actuator_cfg`.

- [ ] **Step 3: Port the strict loader from the frozen source**

Use the exact implementation from:

```text
D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\
A1_base_main_202608\A1_Base-main_202608\A1_Base-main\gogo-learn\
isaaclab_ext\a1_locomotion\pace_actuator_cfg.py
```

Create it as `pace_manifest_actuator_cfg.py`, preserving these public APIs exactly:

```text
@dataclass(frozen=True)
class A1PaceActuatorEvidence:
    fit_manifest_path: Path
    fit_manifest_sha256: str
    mean_path: Path
    mean_sha256: str
    joint_order: tuple containing 12 strings

load_fitted_a1_evidence(fit_manifest_path: Path, *, pace_repository_root: Path) -> A1PaceActuatorEvidence
load_fitted_a1_actuator(fit_manifest_path: Path, *, pace_repository_root: Path)
```

Change only package discovery: prepend `Path(pace_repository_root) / "source" / "pace_sim2real"` before importing `pace_sim2real`; do not reference the old local motor-identification directory.

- [ ] **Step 4: Run tests and verify GREEN**

Expected: both tests pass and printed evidence uses `b2a0b709`, never `7120f083`.

- [ ] **Step 5: Commit**

```powershell
git add gogo-learn/tests/test_a1_pace_dreamwaq_manifest.py gogo-learn/isaaclab_ext/a1_locomotion/pace_manifest_actuator_cfg.py
git commit -m "feat(dreamwaq): add manifest-bound official PACE loader"
```

### Task 2: Add Minimal Combined Environments

**Files:**

- Create: `gogo-learn/tests/test_a1_pace_dreamwaq_env_cfg.py`
- Create: `gogo-learn/isaaclab_ext/a1_locomotion/pace_dreamwaq_env_cfg.py`

- [ ] **Step 1: Write failing config tests**

```python
def test_midrough_uses_official_pace_and_dreamwaq_timing(monkeypatch):
    monkeypatch.setenv("A1_PACE_REPOSITORY_ROOT", str(PACE_ROOT))
    monkeypatch.setenv("A1_PACE_FIT_MANIFEST", str(PACE_MANIFEST))
    cfg = GogoA1PaceDreamWaQMidRoughEnvCfg()
    assert cfg.sim.dt == pytest.approx(0.002)
    assert cfg.decimation == 10
    assert cfg.sim.dt * cfg.decimation == pytest.approx(0.02)
    assert set(cfg.scene.robot.actuators) == {"base_legs"}
    assert cfg.scene.robot.actuators["base_legs"].class_type.__name__ == "PaceDCMotor"
    assert cfg.events.actuator_gains is None
    assert cfg.scene.terrain.terrain_type == "generator"
    assert cfg.pace_mean_sha256 == EXPECTED_MEAN_SHA256


def test_roughgeo_keeps_full_dreamwaq_terrain(monkeypatch):
    monkeypatch.setenv("A1_PACE_REPOSITORY_ROOT", str(PACE_ROOT))
    monkeypatch.setenv("A1_PACE_FIT_MANIFEST", str(PACE_MANIFEST))
    cfg = GogoA1PaceDreamWaQRoughGeoEnvCfg()
    assert cfg.scene.terrain.terrain_generator is not None
    assert cfg.scene.terrain.terrain_generator.curriculum is True
    assert cfg.pace_mean_sha256 == EXPECTED_MEAN_SHA256
```

- [ ] **Step 2: Run simulator-backed tests and verify RED**

Expected: missing `pace_dreamwaq_env_cfg`.

- [ ] **Step 3: Implement only the four foundational classes**

```python
def _apply_pace_fitted_actuator(cfg) -> None:
    actuator, evidence = load_fitted_a1_actuator(
        _required_environment_path("A1_PACE_FIT_MANIFEST"),
        pace_repository_root=_required_environment_path("A1_PACE_REPOSITORY_ROOT"),
    )
    cfg.scene.robot.actuators = {"base_legs": actuator}
    cfg.sim.dt = 0.002
    cfg.decimation = 10
    if getattr(cfg.scene, "height_scanner", None) is not None:
        cfg.scene.height_scanner.update_period = 0.02
    cfg.events.actuator_gains = None
    cfg.pace_fit_manifest_path = str(evidence.fit_manifest_path)
    cfg.pace_fit_manifest_sha256 = evidence.fit_manifest_sha256
    cfg.pace_mean_path = str(evidence.mean_path)
    cfg.pace_mean_sha256 = evidence.mean_sha256
```

Define train/play subclasses for `GogoA1PaceDreamWaQFlatStartEnvCfg`, `Forward`, `MidRough`, and `RoughGeo`; every `__post_init__` calls its corresponding DreamWaQ parent first and `_apply_pace_fitted_actuator` second.

- [ ] **Step 4: Run tests and verify GREEN**

Expected: exact `PaceDCMotor`, 0.02 s policy period, PACE hashes, and all DreamWaQ terrain assertions pass.

- [ ] **Step 5: Commit**

```powershell
git add gogo-learn/tests/test_a1_pace_dreamwaq_env_cfg.py gogo-learn/isaaclab_ext/a1_locomotion/pace_dreamwaq_env_cfg.py
git commit -m "feat(dreamwaq): add official PACE terrain environments"
```

### Task 3: Register Tasks And DreamWaQ Runners

**Files:**

- Modify: `gogo-learn/isaaclab_ext/a1_locomotion/__init__.py`
- Modify: `gogo-learn/isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py`
- Test: `gogo-learn/tests/test_a1_pace_dreamwaq_env_cfg.py`

- [ ] **Step 1: Add failing registration assertions**

```python
for task in (
    "Gogo-A1-PACE-DreamWaQ-FlatStart-v0",
    "Gogo-A1-PACE-DreamWaQ-FlatStart-Play-v0",
    "Gogo-A1-PACE-DreamWaQ-Forward-v0",
    "Gogo-A1-PACE-DreamWaQ-Forward-Play-v0",
    "Gogo-A1-PACE-DreamWaQ-MidRough-v0",
    "Gogo-A1-PACE-DreamWaQ-MidRough-Play-v0",
    "Gogo-A1-PACE-DreamWaQ-RoughGeo-v0",
    "Gogo-A1-PACE-DreamWaQ-RoughGeo-Play-v0",
):
    assert gym.spec(task) is not None
```

- [ ] **Step 2: Verify RED**

Expected: task IDs are absent.

- [ ] **Step 3: Add runner aliases**

```python
@configclass
class GogoA1PaceDreamWaQFlatStartPPORunnerCfg(GogoA1DreamWaQFlatStartPPORunnerCfg):
    experiment_name = "gogo_a1_pace_dreamwaq_flat_start_v0"


@configclass
class GogoA1PaceDreamWaQForwardPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    experiment_name = "gogo_a1_pace_dreamwaq_forward_v0"


@configclass
class GogoA1PaceDreamWaQMidRoughPPORunnerCfg(GogoA1DreamWaQMidRoughPPORunnerCfg):
    experiment_name = "gogo_a1_pace_dreamwaq_midrough_v0"


@configclass
class GogoA1PaceDreamWaQRoughGeoPPORunnerCfg(GogoA1DreamWaQRoughGeoPPORunnerCfg):
    experiment_name = "gogo_a1_pace_dreamwaq_roughgeo_v0"
```

- [ ] **Step 4: Register the eight train/play task IDs with their exact env and runner entry points**

- [ ] **Step 5: Verify GREEN and commit**

```powershell
git add gogo-learn/isaaclab_ext/a1_locomotion/__init__.py gogo-learn/isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py gogo-learn/tests/test_a1_pace_dreamwaq_env_cfg.py
git commit -m "feat(dreamwaq): register PACE DreamWaQ stages"
```

### Task 4: Enforce Checkpoint And Numerical Compatibility

**Files:**

- Modify: `gogo-learn/gogo_learn/dreamwaq/model.py`
- Create: `gogo-learn/training/validate_a1_pace_dreamwaq.py`
- Test: `gogo-learn/tests/test_dreamwaq_model.py`

- [ ] **Step 1: Add failing finite-distribution tests**

Test NaN/Inf actor means and negative/NaN std inputs; require finite means clamped to `[-20,20]` and finite std in `[1e-4,2]`.

- [ ] **Step 2: Verify RED**

- [ ] **Step 3: Port the remote numerical guards only**

Apply the exact 12-line semantic diff from the frozen `gogo_learn/dreamwaq/model.py`: clamp/nan-to-num inference and actor means; sanitize scalar/log standard deviations before constructing `Normal`. Do not change CENet dimensions or sampling behavior.

- [ ] **Step 4: Validate the model-998 file contract**

The validator requires SHA-256 `e4d829c9b21ed35b662b09b05c74f4551860057a0cfc2cf8a186070df6938b18`, iter 998, CENet `(128,225)->(64,128)->(35,64)`, actor first layer `(512,64)`, critic first layer `(512,235)`, and a non-empty optimizer state.

- [ ] **Step 5: Run tests and commit**

```powershell
git add gogo-learn/gogo_learn/dreamwaq/model.py gogo-learn/tests/test_dreamwaq_model.py gogo-learn/training/validate_a1_pace_dreamwaq.py
git commit -m "fix(dreamwaq): guard PACE continuation numerics"
```

### Task 5: Add Windows Launchers

**Files:**

- Create: `run_windows_pace_dreamwaq_play.cmd`
- Create: `run_windows_pace_dreamwaq_train.cmd`

- [ ] **Step 1: Define the shared immutable environment**

Both launchers set:

```text
A1_PACE_REPOSITORY_ROOT=D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\pace-sim2real
A1_PACE_FIT_MANIFEST=%A1_PACE_REPOSITORY_ROOT%\logs\pace\a1\26_08_13_14-55-03\a1_pace_fit_manifest.posthoc.json
PYTHONPATH=%A1_PACE_REPOSITORY_ROOT%\source\pace_sim2real;D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\runtime\rsl_rl_3_0_1;%GOGO%;D:\NVIDIA\IsaacLab\scripts\reinforcement_learning\rsl_rl;%ROOT%\A1_Base;%PYTHONPATH%
```

The play launcher uses `Gogo-A1-PACE-DreamWaQ-MidRough-Play-v0` and exact model-998 path. The train launcher uses `Gogo-A1-PACE-DreamWaQ-MidRough-v0`, full resume, low default environment count 128, and two iterations unless explicitly overridden.

- [ ] **Step 2: Add fail-closed path checks before Python starts**

Every missing manifest, mean, checkpoint, or PACE package path exits nonzero.

- [ ] **Step 3: Commit**

```powershell
git add run_windows_pace_dreamwaq_play.cmd run_windows_pace_dreamwaq_train.cmd
git commit -m "feat(dreamwaq): add Windows PACE launchers"
```

### Task 6: Execute The Acceptance Ladder

**Files:**

- Verify: all files above
- Generate only: ignored logs/checkpoints under `gogo-learn/logs`

- [ ] **Step 1: Run pure and simulator-backed tests**

Expected: manifest, environment, registration, and DreamWaQ tests all pass.

- [ ] **Step 2: Run a 1-env, 1,000-step CUDA inference validation**

Hard gates: correct model/hash, `PaceDCMotor`, 225D actor history, 235D critic, 12D actions, finite observations/actions/robot state, no native crash, and policy period 0.02 s.

- [ ] **Step 3: Run a 64-env, 600-step fixed-command evaluation**

Record terrain type/level, vx, done, CENet output, torque bounds, and joint-limit metrics. This is a compatibility baseline; do not claim final terrain quality because the source run finished with terrain level 0 and last-20 base-contact fraction about 0.149.

- [ ] **Step 4: Resume model 998 for two iterations with 128 environments**

Hard gates: optimizer loads, iteration advances monotonically, actor/CENet/critic parameters change, all losses finite, PACE hash remains `b2a0b709`, and a new checkpoint is saved without overwriting the source snapshot.

- [ ] **Step 5: Run the new checkpoint for 1,000 steps**

Hard gates: finite behavior and no regression in termination count relative to Step 2.

## Acceptance Standards

- The Windows task reports `DreamWaQActorCritic`, `DreamWaQPPO`, 5x45 history, and 235D critic.
- Runtime actuator is exactly official `PaceDCMotor`; external latency patch is disabled because delay is internal.
- PACE manifest/mean hashes are `2cc635eec142e3a1b209906e2cb8bb4cbd0024faef80299a370de89def36aed8` and `b2a0b709ffa74ff745d58e43034deaa7692458eacb20a1524cc7cb7ba9b41287`; the local `7120f083ecb206ec0390f14e5fe112b575d0d321a4e36977547a2048c86d1b89` mean is rejected.
- Model-998 SHA-256 is `e4d829c9b21ed35b662b09b05c74f4551860057a0cfc2cf8a186070df6938b18`; full optimizer resume succeeds.
- Physics/control timing is 0.002 x 10 = 0.02 s.
- Imported RSL-RL version is exactly 3.0.1 and `RolloutStorage.add_transitions` exists.
- MidRough and RoughGeo tasks retain their original terrain generators and curricula.
- No current A1_Base user edits are overwritten and no remote training files are modified.
- AMP work remains blocked until every hard gate above passes.

## Self-Review

- Spec coverage: exact remote code, PACE artifact, DreamWaQ architecture, terrain environment, checkpoint resume, and Windows runtime each have tasks and hard gates.
- Red-flag scan: every execution path and artifact hash is explicit.
- Type consistency: every stage uses the same `PaceDCMotor`, mean hash, 225D history, 235D critic, and 12D action contract.
