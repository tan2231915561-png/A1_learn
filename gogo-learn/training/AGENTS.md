# Training Handoff Preferences

Do not create or enable scheduled tasks or heartbeat automations for training
unless the user explicitly requests scheduling for that run. This preference
also applies to completion monitoring.

For every training launch, provide a clickable TensorBoard link filtered to the
actual new run and a complete executable PowerShell inference command. Open that
TensorBoard URL in Codex after confirming its event data is visible.

Inference defaults to one A1 on a plane, with held WASD controls. Use
start_dreamwaq_flat_wasd.ps1 for DreamWaQ checkpoints; pass a checkpoint file or
the exact run directory. Selecting a directory resolves its latest numeric
model checkpoint without crossing into another experiment. Do not start GUI
inference merely because the user requests its command.

For single-dog WASD inference, default to CPU policy/CENet computation and CPU
physics with GPU rendering. The shared launcher accepts `-Device cuda:0` to
explicitly opt back into GPU computation. Training continues to use its own
device configuration.
