# Single-dog CPU inference

The user approved CPU Actor/CENet inference and CPU physics with GPU rendering
for their usual single-dog manual play session on 2026-10-20.

The shared `training/start_dreamwaq_flat_wasd.ps1` launcher will default its
`Device` argument to `cpu` and forward it as Isaac Lab's existing `--device`
option. `cuda` and `cuda:N` remain explicit overrides. Isaac Lab's AppLauncher
continues to select the rendering GPU independently of the CPU simulation
device. The current experiment's `infer_latest.ps1` forwards the same option.

Keep checkpoint selection within the requested run, existing controls, speed
limits, and terrain presets. No changes to training processes or settings.

Verification covers the real PowerShell dry-run command, latest numeric
checkpoint selection, CPU default, CUDA override, and a bounded CPU simulation
using a real checkpoint. No speedup is claimed without comparable measurements.
