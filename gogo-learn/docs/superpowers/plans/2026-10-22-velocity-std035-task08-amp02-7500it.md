# A1 std035 task08 AMP02 continuation plan

> **For agentic workers:** Execute inline using the executing-plans workflow for the already authorized operational launch.

**Goal:** Resume model40499 for 7500 updates with XY std0.35 and task/style0.8/0.2.

**Architecture:** Dedicated experiment scripts and Hydra overrides reuse the existing trainer; shared reward and algorithm code stay as read.

**Tech Stack:** PowerShell, Python, PyTorch, Isaac Lab, TensorBoard.

Experiment: C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn\outputs\2026-10-22\from_model40499_terrain60complex_std035_task08_amp02_continue7500it_20261022

- [x] Verify completed model40499, AMP and optimizer/curriculum keys and all finite tensors.
- [x] Prepare experiment.json, start_training.ps1, start_tensorboard.ps1 and infer_latest.ps1 from the previous experiment. Change only std/std_y0.35, mix0.8/0.2 and the authorized budget.
- [x] Run powershell -ExecutionPolicy Bypass -File "C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn\outputs\2026-10-22\from_model40499_terrain60complex_std035_task08_amp02_continue7500it_20261022\start_training.ps1" -DryRun; parse all PowerShell files and inspect overrides.
- [x] Launch start_training.ps1 once; assert no existing trainer; check saved env.yaml/agent.yaml diff and source loading log.
- [x] Compare first saved checkpoint optimizer/AMP counters and terrain restoration, verify real finite event steps advance.
- [x] Run start_tensorboard.ps1 -Port 6053; verify tags and steps using HTTP, open URL in Codex and provide executable infer_latest.ps1 -TerrainPreset mixed command.
