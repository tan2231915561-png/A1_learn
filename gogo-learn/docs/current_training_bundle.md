# Current A1 DreamWaQ + AMP bundle

Active run (2026-10-16):
`2026-10-16_10-52-22_resume_model21800_windows_update_terrain_fixes_critic261_sampled_task09_amp01_to40097_20261016`.
Its exact TensorBoard URL, latest-model inference script, launch settings and
effective configuration/checkpoint verification are saved in
`outputs/2026-10-16/resume21800_after_windows_update/`.
Windows Update rebooted the host at 03:29. Training resumed from the last
saved model_21800 with PPO/CENet optimizer and curriculum state preserved;
18,297 additional iterations retain the original target of 40,097. The older
latest-model inference script forwards to this continuation's script.

This document describes the code and data committed on the companion branch
`codex/a1-dreamwaq-amp-training-bundle`. Training outputs are intentionally
kept local; the branch contains the implementation, tests, launcher scripts,
and the small dataset used by the current run.

## Active training path

- Task: `Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-Sampled-v0`
- Environment entry: `isaaclab_ext/a1_locomotion/privileged_critic_env_cfg.py`
- Training entry: `training/isaaclab_train.py`
- AMP/PPO implementation: `gogo_learn/dreamwaq/amp_rsl_rl.py`,
  `gogo_learn/dreamwaq/runner.py`, and `gogo_learn/dreamwaq/model.py`
- Main continuation launcher:
  `training/start_amp_privileged_continuation.ps1`
- Common short-run launcher:
  `training/start_amp_flat_calibrated_short_run.ps1`

The terrain continuation launcher defaults to 1,024 environments, 24 steps per
environment, checkpoints every 100 iterations, and the public terrain
traversal curriculum. Complex-terrain resets use the simulator's generic state; expert
state initialization is reserved for the dedicated flat task. The launcher
still passes the current AMP manifest through `GOGO_AMP_MANIFEST` for AMP
training and enables abnormal-frame filtering.

The current launcher uses the requested reward mix (`task=0.9`,
`amp=0.1`) through the configured AMP reward mode. The actual coefficient and
all runtime overrides are printed as JSON by the launcher before the training
process starts. Use `-DryRun` to inspect the complete resolved configuration
without launching IsaacLab:

```powershell
Set-Location .\gogo-learn
.\training\start_amp_privileged_continuation.ps1 `
  -Checkpoint .\logs\rsl_rl\<run>\model_<step>.pt `
  -Iterations 20000 `
  -NumEnvs 1024 `
  -DryRun
```

Replace `<run>` and `<step>` with a local checkpoint. The checkpoint, optimizer
state, replay contents, and TensorBoard event files are not part of this
branch, because they are large and machine-specific.

As of 2026-10-16, the privileged task inherits the previously validated
Go2-zero-offset terrain recovery environment: physical self-collision,
clearance weight -0.5, episode-long rough traversal commands, reported PACE
torques and ±0.035 rad startup zero offsets. Its critic has 261 inputs and
training samples velocity/context codes. Six observation source frames provide
five past CENet frames and a clean current reconstruction target. Loading old
20097 weights does not override this corrected training timing. Matching
inference uses `Gogo-A1-PACE-DreamWaQ-AMP-Privileged-Play-v0` and deterministic
encoding. See `docs/critic_privileged_sampling.md` for migration details.

## Height cost and command curriculum

The calibrated reward profiles (`flat_go2_calibrated_no_clearance` and
`flat_go2_calibrated`) use `-5 * abs(height - 0.314)`, matching the local GO2
fork's height cost shape. The height measurement still uses the local finite
terrain ray hits shared with AMP. The TensorBoard tag remains
`Episode_Reward/base_height_l2` for continuity, but this calibrated cost is now
L1. Other reward profiles retain their previous height function.

The terrain training task starts with x `[-0.6, 0.8]` m/s, y `[-0.3, 0.3]`
m/s, and yaw `[-1.1, 1.1]` rad/s. Once per maximum episode duration, it checks
the accumulated completed-episode tracking rewards. Linear tracking above
80% expands both x bounds by 0.2 m/s, limited to `[-1, 2]`; angular tracking
above 85% expands yaw by 0.2 rad/s, limited to `[-1.5, 1.5]`. The y range
stays fixed. Failed short episodes count against the full episode duration,
as in GO2. This uses GO2's thresholds and step size with A1's existing final
command limits, rather than GO2's symmetric final x/yaw limits.

Inspect `Curriculum/command_velocity/x_min`, `x_max`, `yaw_min`, `yaw_max`,
`linear_tracking`, and `angular_tracking` in TensorBoard. The AMP checkpoint
contains `command_curriculum_state`, so resuming preserves expanded bounds
and the remaining update window even when optimizer state is reset. Old
checkpoints without this field start at the configured initial ranges.
Play tasks and `GOGO_FIXED_COMMAND` diagnostics disable expansion. Command
range overrides set the initial ranges; keep x/yaw inside the curriculum's
configured final limits. Reward-mode and AMP-state settings are independent
of this curriculum.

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
