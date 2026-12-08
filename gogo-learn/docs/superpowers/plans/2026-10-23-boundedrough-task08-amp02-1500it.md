# Bounded rough task08 AMP02 continuation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Start 1500 verified continuation updates from model_56490 with bounded rough in training and inference, task/AMP 0.8/0.2 and angular XY penalty -0.30.

**Architecture:** Add two derived task configurations sharing one terrain-only replacement helper. Reuse the existing generator and continuation scripts with exact source/configuration guards. Execute in the existing isolated worktree; preserve unrelated edits.

**Tech Stack:** IsaacLab, PyTorch, Gymnasium, pytest, PowerShell, TensorBoard.

## Task 1: Terrain-only task wiring

Files: create `isaaclab_ext/a1_locomotion/bounded_rough_env_cfg.py` and `tests/test_bounded_rough_task_cfg.py`; modify task registration in `isaaclab_ext/a1_locomotion/__init__.py`.

- [x] Add regression tests: both task IDs registered; instantiated train/play use the bounded generator; all configuration outside random_rough equals the respective parent. Preserve common rough parameters and leave baseline tasks unchanged.
- [x] Run `D:\NVIDIA\env_isaaclab\Scripts\python.exe -m pytest tests/test_bounded_rough_task_cfg.py -q`; expect an assertion that task registration is missing.
- [x] Implement a helper copying `proportion,size,border_width,horizontal_scale,vertical_scale,slope_threshold` into HfCurriculumRoughTerrainCfg, called after each parent's post-init. Register train/play tasks with the existing continuation runner classes.
- [x] Run the config test and `tests/test_curriculum_rough_terrain.py`; require success.

## Task 2: Guarded continuation artifacts

Files: new experiment under `outputs/2026-10-23/from_model56490_terrain75complex_boundedrough_std020_ang030_task08_amp02_continue1500it_20261023/`.

- [x] Write experiment metadata, launch/inference/TensorBoard scripts and startup/completion verifiers. Source SHA256 is `780fb7e3d8ee57e8dc2cb88c3db09b2c4aacb0fb66eea02b76664848498219bf`.
- [x] Launch guard checks previous verified completion, source checksum and no existing trainer. Launch arguments select the new train task and ang_vel_xy_l2=-0.30; AMP task lerp=0.8. Budget1500, expected final57989.
- [x] Inference script selects the corresponding bounded rough play task and resolves only this experiment's latest numeric checkpoint.
- [x] Request focused independent review of task wiring and continuation guards. Correct material findings before launch.

## Task 3: Launch and verify

- [x] Start the new training via its guarded PowerShell script. Confirm exact RunName process and source/curriculum restoration logs.
- [x] After checkpoint56500, run verify_start.py: actual saved configuration only differs in rough, angular penalty and task/AMP; policy/CENet/AMP tensors finite and updated; optimizer steps and real events increase.
- [x] Start TensorBoard on free port6064, verify tags and scalar steps over HTTP, then open the filtered URL in Codex.
- [x] Save a quiet completion monitor scoped to this run, final57989, with no automatic restarts or retuning. Mark only completed tasks and provide clickable TensorBoard plus full inference command.
