# Training Diagnostics Throughput Implementation Plan

> **For agentic workers:** Use executing-plans to implement this plan task by task in the existing managed worktree.

**Goal:** Reduce synchronization/logging overhead without changing A1 training behavior.

**Architecture:** Project-owned diagnostics helpers provide cached terrain summaries, device-batched finite checks and CPU episode reductions. Baseline remains selectable with `GOGO_FAST_TRAINING_DIAGNOSTICS=0`; optimized mode uses `1`. The project runner overrides episode reporting without editing the bundled runtime.

**Tech Stack:** Python3.11, PyTorch, RSL-RL3.0.1, IsaacLab, PowerShell.

- [x] Save current checkpoint metadata and start baseline200 from that checkpoint with existing launchers; verify4096/75%flat/AMPoff/exact curriculum restore.
- [x] Add failing tests in `tests/test_training_diagnostics.py`: tensor/vector episode averages with missing and empty terms, one scalar-read per device for healthy finite checks, named NaN/Inf failures, and terrain histograms matching direct masks after types/config changes.
- [x] Implement `gogo_learn/dreamwaq/training_diagnostics.py`; wire it into `rsl_rl.py`, `runner.py`, and the two read-only terrain summary paths in `mdp.py`. Keep original branches when the switch is0. Validate using `D:\NVIDIA\env_isaaclab\Scripts\python.exe -m unittest tests.test_training_diagnostics -v` with the configured RSL runtime on PYTHONPATH.
- [x] Run existing DreamWaQ/AMP/curriculum regression tests and request focused code review of only this task's diff. Resolve correctness issues before adopting changes.
- [x] After baseline exits normally with its final checkpoint, launch optimized200 from the identical input checkpoint. Confirm event data and supply TensorBoard plus executable manual inference command for both runs.
- [x] Compare steady-state event wall intervals and samples/sec, verify saved env/agent configurations and all terrain metric tags. Check non-finite/error logs and complete checkpoint learning state.
- [x] Resume the selected200-it final checkpoint toward original iteration33997. Save comparison report and launch verification; supply its TensorBoard and manual inference command. Do not alter reward/terrain/optimizer settings or commit unrelated changes.
