# DreamWaQ AMP Terrain Continuation Implementation Plan

> **For agentic workers:** Use the existing checkout and execute the authorized tasks below in order. Preserve unrelated working changes.

**Goal:** Continue the latest task 0.9 / AMP 0.1 DreamWaQ checkpoint for 20,000 iterations on mixed terrain, applying 85% expert resets only to explicit flat terrain.

**Architecture:** Add a separate task derived from the calibrated flat configuration. Use the existing rough generator, curriculum and flat-column mask, adding a 20% plane allocation. Gate expert reset before sampling; keep ordinary resets on rough terrain. Keep the trained network and optimizer/AMP state; checkpoint replay contents are not serialized and refill on resume.

**Tech Stack:** IsaacLab, PyTorch, unittest, PowerShell.

## Task 1: Reset safety

- [x] Add behavioral tests for mixed reset batches, all-rough terrain, unknown layouts, subset resets and 85% flat eligibility.
- [x] Run `python -m unittest tests.test_amp_expert_reset_application -v` and observe failures on non-flat state writes.
- [x] Recognize actual planes in `amp_flat_terrain_mask`; filter reset IDs with that mask before expert sampling.
- [x] Log flat-eligible resets, rough skips and expert fraction within eligible flat resets.
- [x] Re-run reset and terminal-state tests.

## Task 2: Dedicated mixed-terrain task

- [x] Register `Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Curriculum-v0` with the existing continuation runner.
- [x] Add a config inheriting the calibrated flat task; copy the public rough generator with 20% flat and 80% original terrain proportions, 10 rows, 25 columns and initial levels 0..3. Twenty-five columns allocate all seven terrain kinds.
- [x] Retain periodic pushes, calibrated task penalties, disabled foot clearance and original observation/action contracts.
- [x] Use `finite_base_height_l2` with the existing local height scanner and target 0.314.
- [x] Test configuration isolation and exercise actual generated terrain, expert reset, observations and curriculum on a small simulation.

## Task 3: Launch and handoff

- [x] Extend the existing launcher with an explicit task selector and add a 20,000-iteration wrapper preserving optimizer/AMP state.
- [x] Dry-run the wrapper with the exact newest model from the current experiment.
- [x] Review changes, stop only the matching GUI inference processes and launch 1024 environments with 100-iteration saves.
- [x] Verify loaded states and finite first updates; confirm TensorBoard event data, open a filtered link and provide the single-A1 WASD inference command.

## Results

Sixteen focused reset/terminal tests and 43 DreamWaQ AMP/configuration regressions passed. The 64-environment real simulation passed 200 steps and verified non-flat state isolation, strict checkpoint loading, unchanged action/observation contracts and real importer curriculum upgrades/downgrades. Actual terrain columns are 5 flat, 7 ascending stairs, 7 descending stairs, 2 boxes, 2 rough, 1 uphill and 1 downhill.

Fixed a pre-existing curriculum bug: repeated resets before the first physics step accessed missing termination buffers. Zero-length episodes now also ignore stale termination flags. Random, non-curriculum generator layouts fail closed for expert reset because terrain kinds cannot be inferred by column.

Run: `2026-10-10_02-11-46_from_model20097_terrain_rsi_flat85_task09_amp01_continue20000it_20261010`. First checkpoint `model_20100.pt` passed startup auditing: 23 shared PPO/AMP and 12 CENet optimizer states advanced from Adam step 10000 to 10080; AMP update count 500 to 504; normalizer count retained and increased; all model/discriminator tensors finite; replay refilled to 98304 transitions. See `outputs/2026-10-10/amp_terrain_continuation_startup_audit.json` and `amp_terrain_curriculum_smoke.json`.

## Validation Limits

AMP remains enabled on rough terrain at 0.1 weight. The expert dataset was recorded on flat ground, so discriminator accuracy there is not by itself evidence of terrain skill. Generic reset uses each tile's own origin and its existing safe central platform. Terrain curriculum starts from 0..3 because the source checkpoint was trained on a plane. Long-run policy improvement requires evaluation; startup checks establish implementation correctness only.
