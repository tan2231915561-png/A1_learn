# Current A1 DreamWaQ + AMP bundle

This document describes the code and data committed on the companion branch
`codex/a1-dreamwaq-amp-training-bundle`. Training outputs are intentionally
kept local; the branch contains the implementation, tests, launcher scripts,
and the small dataset used by the current run.

## Active training path

- Task: `Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Curriculum-v0`
- Environment entry: `isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py`
- Training entry: `training/isaaclab_train.py`
- AMP/PPO implementation: `gogo_learn/dreamwaq/amp_rsl_rl.py`,
  `gogo_learn/dreamwaq/runner.py`, and `gogo_learn/dreamwaq/model.py`
- Main continuation launcher:
  `training/start_amp_terrain_curriculum_long_run.ps1`
- Common short-run launcher:
  `training/start_amp_flat_calibrated_short_run.ps1`

The terrain continuation launcher defaults to 1,024 environments, 24 steps per
environment, checkpoints every 100 iterations, the public terrain curriculum,
and flat-only expert-state initialization. It passes the current AMP manifest
through `GOGO_AMP_MANIFEST` and enables abnormal-frame filtering.

The current launcher uses the reference-style reward mix (`task=0.9`,
`amp=0.1`) through the configured AMP reward mode. The actual coefficient and
all runtime overrides are printed as JSON by the launcher before the training
process starts. Use `-DryRun` to inspect the complete resolved configuration
without launching IsaacLab:

```powershell
Set-Location .\gogo-learn
.\training\start_amp_terrain_curriculum_long_run.ps1 `
  -Checkpoint .\logs\rsl_rl\<run>\model_<step>.pt `
  -Iterations 20000 `
  -NumEnvs 1024 `
  -DryRun
```

Replace `<run>` and `<step>` with a local checkpoint. The checkpoint, optimizer
state, replay contents, and TensorBoard event files are not part of this
branch, because they are large and machine-specific.

## Dataset contract

The active manifest is:

```text
data/amp/a1_pace_mpc_actual_complete_ramps_20261008_015343/manifest.json
```

It contains 10 converted sequences, 2,636 frames in total, sampled at 50 Hz.
Each AMP state is 31D and each transition is 62D with this contract:

```text
dof_pos (12)
+ base_lin_vel (3)
+ base_ang_vel (3)
+ dof_vel (12)
+ base_height (1)
```

The joint order is the A1 order `FL, FR, RL, RR`, with hip, thigh, and calf
for each leg. The manifest stores source and converted SHA-256 values, so a
new conversion can be checked without trusting file names.

The data currently covers backward, forward-fast, lateral, turning, and mixed
commands. `forward_slow` and `forward_medium` are listed as required styles in
the manifest but have no files; the only forward-only sequence is the
`forward_fast` sequence at approximately `0.8 m/s`. Do not describe this
dataset as full speed coverage until those two styles are recorded and added.

## What is deliberately excluded

The repository ignores local `logs/`, `outputs/`, TensorBoard event files,
checkpoint files, and generated experiment logs. It also ignores all other
AMP dataset snapshots. This keeps the branch reproducible without mixing old
experiments into the active data contract. The original source collection is
recorded in the manifest, including its source path and hashes.

## Verification

Run the Python tests from `gogo-learn` with the IsaacLab Python environment:

```powershell
D:\NVIDIA\env_isaaclab\Scripts\python.exe -m pytest -q tests
```

The tests cover the AMP checkpoint contract, 31D dataset/replay contract,
CENet history target, reward profiles, terrain curriculum, runtime controls,
and launcher configuration. IsaacLab runtime smoke tests still require the
local IsaacLab installation and its configured PACE dependencies.
