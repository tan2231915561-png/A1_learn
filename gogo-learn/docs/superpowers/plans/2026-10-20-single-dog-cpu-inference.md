# Single-dog CPU Inference Implementation Plan

> **For agentic workers:** Use executing-plans inline for this small approved change. Steps use checkbox tracking.

**Goal:** Default single-dog WASD inference to CPU computation while retaining GPU rendering and an explicit CUDA override.

**Architecture:** Forward a validated PowerShell `Device` parameter to the existing Isaac Lab `--device` option. The active experiment wrapper exposes the same argument; no simulator or training architecture changes are needed.

**Tech Stack:** PowerShell, Python unittest, Isaac Lab, PyTorch.

## Task 1: Verify and implement device forwarding

- [x] Add `tests/test_dreamwaq_wasd_launcher_device.py` using subprocess invocation of the actual launcher with `-DryRun`, a temporary run directory, and dummy numeric checkpoints. Assert `--device cpu` by default, `--device cuda:0` with override, and selection of `model_100.pt` over `model_9.pt`.
- [x] Run `D:\NVIDIA\env_isaaclab\Scripts\python.exe -m unittest discover -s tests -p test_dreamwaq_wasd_launcher_device.py -v`; expect failure because the launcher lacks `Device` forwarding.
- [x] Add `[ValidatePattern('^(cpu|cuda(:[0-9]+)?)$')][string]$Device = 'cpu'` to `training/start_dreamwaq_flat_wasd.ps1` and forward `'--device', $Device` in the Python arguments. Add the same default and forwarding to the current experiment's `infer_latest.ps1`.
- [x] Re-run the new tests and existing GUI launcher/control tests. Dry-run the experiment wrapper with default CPU and explicit CUDA.

## Task 2: Verify the real CPU execution path

- [x] Run the existing teleop Python script against a real checkpoint with `--device cpu --num_envs 1 --terrain-preset flat --headless --enable_cameras --steps 100`, using the dependency environment from the shared launcher. Save stdout/stderr in outputs; do not stop training or user-controlled inference.
- [x] Confirm CPU simulation initialization, successful checkpoint loading, `GOGO_GUI_READY`, advancing heartbeat, and process exit without a traceback. Inspect AppLauncher rendering-device configuration and renderer logs for GPU selection.
- [x] Review only this task's diff, update these checkboxes with results, and provide the full current-experiment CPU inference command plus the CUDA override. State performance limits accurately.

## Verification results

The two launcher tests first failed on the missing device argument, then passed
with the implementation. Sixteen existing GUI tests also passed. Both current
experiment dry-runs selected `model_26300.pt` from the correct run and forwarded
the requested CPU/CUDA option.

The real offscreen-rendering smoke run used `model_26300.pt`, completed 100
steps, and exited with code 0. Its log showed `Using device: cpu`, simulation
device `cpu`, the RTX 5070 as the active D3D12 rendering GPU, checkpoint load,
`GOGO_GUI_READY`, and heartbeats through step 99. Stderr was empty. Logs are in
`outputs/2026-10-20/from_model24999_terrain75flat_curriculumreset02_complexmean_numenv4096_1500it/cpu_inference_smoke.out.log`
and the corresponding `.err.log`. This is a CPU execution check, not a CUDA/CPU
performance comparison or an interactive viewport acceptance test.
