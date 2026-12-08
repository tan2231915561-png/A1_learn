# Terrain-aware posture implementation plan

> **For agentic workers:** Use executing-plans for inline implementation; request an independent code review before launch.

**Goal:** Correct sustained crouching and excessive hip spread on simple terrain while releasing added posture costs on complex terrain and during recovery.

**Architecture:** An opt-in torch-only reward module provides terrain selection, recovery gating, penalties and diagnostics. The existing variable-tread zero-offset task installs these rewards only for the new launcher switch. Existing launches keep their behavior.

**Tech Stack:** Python/PyTorch, IsaacLab, RSL-RL 3.0.1, PowerShell.

- [x] Add behavioral tests in tests/test_terrain_posture.py for simple/complex columns, terrain changes, inversion/tilt/velocity/reset/push release, default-angle tolerance, monotonic excess, height-ray validity, baseline coefficient preservation and grouped diagnostics. Run with D:/NVIDIA/env_isaaclab/Scripts/python.exe -m pytest tests/test_terrain_posture.py -q and observe missing-feature failure.
- [x] Implement gogo_learn/dreamwaq/terrain_posture.py and opt-in configuration in isaaclab_ext/a1_locomotion/variable_tread_env_cfg.py. Add post-step diagnostic handoff in envs.py. Run the behavioral tests and existing height, command, AMP, zero-offset and variable-tread regression tests using the pinned RSL runtime.
- [x] Extend training/start_speed_posture_continuation.ps1 with an explicit TerrainPosture switch and collision-free run name. Preserve prior defaults. Dry-run the pilot and inspect saved environment/arguments. Request code review and resolve findings.
- [x] Preserve the source checkpoint, previous code revision and metadata. Stop only the old identified trainer after a stable checkpoint is verified. Launch 500 updates/4096 environments and validate actual saved configuration and runtime tensors/optimizer/curriculum progress. Never launch simultaneous trainers.
- [x] Start TensorBoard on a free port, verify finite events and diagnostics, open the exact filtered URL, and create a run-specific CPU inference helper in the user workspace. Record verification results and commit implementation. Report startup evidence separately from locomotion/recovery quality, which still requires evaluation.

## Verified launch

Launched 2026-10-24 03:15 +08:00, 500 updates/4096 environments. Source is model_60000 from the earlier 59486 continuation, SHA256 c4255b662f8c44d89032f76b90e24f5bcd8b5fb74e0aa8d92fa10ccde8fb7f8b. Source checkpoint, source env/agent configs and code archive c986dd8 are preserved under outputs/backups/terrain_posture_20261024_031457. Only old trainer PIDs102352/80708 were stopped. Pilot wrapper/worker PIDs92044/98028. Existing GUI inference remains independent.

Run: 2026-10-24_03-15-12_from_model60000_terrainposture_recovery_500it_20261024_031457. Expected final saved index60499. Pilot source revision f27c0e7. Save interval20, rather than100, provides earlier reviewable checkpoints. The old launcher defaults remain unchanged without -TerrainPosture.

Validation: 82 relevant tests and 5 subtests passed with actual PACE paths and RSL-RL3.0.1. Two additional actual-runner logging regression cases pass, including the reproduced and repaired ordinary-logger late-key omission. Independent reviewer found no pilot-blocking issue; the optional logger issue was also fixed. Initial tests failed as intended before implementation; the broad suite's first attempt lacked the required fit-manifest environment and passed after supplying actual runtime paths.

Startup verification at03:17:25: model_60020 contains184 finite tensors; actor36, critic12, CENet24, AMP6 tensors changed. PPO/CENet Adam steps744680->745100. Observation/action/motor contracts, terrain geometry and command curricula match the source; exact saved curriculum restoration confirmed. Startup encoder randomization remains U(-.035,.035). New complex-terrain added-gate scalars are exactly zero; all226 scalar tags are finite. No inference performance or recovery-preservation claim follows from these startup checks.

Launch, complete environment, configuration diff and startup_verification.json are in outputs/2026-10-24/from_model60000_terrainposture_recovery_500it_20261024_031457. TensorBoard port6069 HTTP confirms the exact run and all new diagnostic tags. Its filtered URL was queued in Codex. No scheduled monitoring was created. The run-specific user helper outputs/a1_training_posture_20261024/infer_latest.ps1 (in D:/A1_DreamWaq/My_unitree_go2_gym) resolves this run only; mixed/CPU dry-run resolved model_60020. GUI inference was not started by this change.
