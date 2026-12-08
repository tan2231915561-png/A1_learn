# AMP Training Switch Implementation Plan

> **For agentic workers:** Execute this approved user-requested change inline with verification checkpoints.

**Goal:** Manage AMP reward and learning with one switch, then start the requested 7500-iteration terrain continuation with AMP disabled.

**Architecture:** Preserve the DreamWaQAMP runner and shared Adam groups for reversible checkpoint loading. Bypass all AMP computation and freeze the discriminator when `amp_enabled=False`; persist the explicit mode and expose it from PowerShell launchers.

**Tech Stack:** Python, PyTorch, RSL-RL, Isaac Lab, PowerShell, TensorBoard.

- [x] Add failing behavioral tests in `tests/test_amp_enable_switch.py`: Off requires no expert files/replay, collects exact task rewards without amp_state, updates actor/critic/CENet while leaving AMP weights/normalizer/counter/moments unchanged, and round-trips AMP persistence. Add PowerShell On/Off dry-run tests and config propagation tests.
- [x] Implement `amp_enabled` in `gogo_learn/dreamwaq/amp_rsl_rl.py` and `isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py`. Keep dormant discriminator/normalizer state and optimizer layout, skip AMP reward/loss/replay/updates when disabled, and record explicit status metrics.
- [x] Apply `GOGO_AMP_ENABLED` consistently in `training/isaaclab_train.py` before saving configuration. Disable expert resets/AMP observation and terminal capture in the environment when Off. Expose `-AmpMode On|Off` in both existing launchers with honest dry-run resource and reward settings.
- [x] Run new behavioral tests, existing AMP/reference/checkpoint/launcher tests and a bounded real resume smoke. Confirm Actor/Critic/CENet update and frozen AMP persistence. Review this task's changes separately from pre-existing workspace edits.
- [x] Save reusable start/infer/TensorBoard scripts and launch metadata under `outputs/2026-10-20/from_model26498_terrain75flat_ampoff_numenv4096_continue7500it`. Start from the completed `model_26498.pt`, preserve all compatible learning/curriculum state, verify saved configs and actual iteration/scalar advancement, then provide the dashboard and command. No GUI inference is required just for handoff.
