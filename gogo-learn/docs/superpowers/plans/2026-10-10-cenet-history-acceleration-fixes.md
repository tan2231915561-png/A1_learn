# CENet History and Control-Step Acceleration Fixes

> **For agentic workers:** Execute the approved fixes inline with regression tests and a final independent code review. Do not restart training.

**Goal:** Fix review items 1 and 2 and stop the current terrain training while preserving checkpoints and logs.

**Architecture:** Continuation environments store six policy frames; the actor takes the current frame and CENet takes the preceding five. A separate clean 45D observation group supplies reconstruction targets, normalized with the existing shared actor statistics. Continuation rewards use the existing control-step acceleration helper. Inference reads checkpoint history metadata, with saved run configuration as a fallback for legacy models.

**Tech Stack:** Python, PyTorch, TensorDict, IsaacLab configclass, unittest, PowerShell.

## Tasks

- [x] Stop only the identified terrain training process and retain the latest saved checkpoint.
- [x] Add failing reconstruction-target and active continuation configuration tests.
- [x] Add `reconstruction_target_group` to the model/config and normalize clean targets using actor history statistics.
- [x] Override continuation policy history to six frames, add a clean current-frame target group, and set the runner to exclude the current frame from CENet.
- [x] Connect `dreamwaq_joint_acc_l2` in continuation train/play; verify 20 ms finite differences and episode-reset handling.
- [x] Persist the history contract in new checkpoints and use it in WASD and generic play before creating the environment; preserve the old five-frame contract when loading legacy checkpoints.
- [x] Verify timestamped frame ordering, clean targets, finite CENet gradients, strict legacy weight loading, and scripted inference parity.
- [x] Run focused CPU tests, IsaacLab configuration checks, and a small finite-step environment check without launching a training run.
- [x] Review only this change, document results, and confirm training remains stopped.

## Files

- Model/config: `gogo_learn/dreamwaq/model.py`, `isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py`.
- Observations/reward wiring: `isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py`.
- Checkpoint/play: `gogo_learn/dreamwaq/runner.py`, `gogo_learn/dreamwaq/checkpoint.py`, `training/isaaclab_dreamwaq_teleop_follow.py`, `training/isaaclab_play.py`.
- Tests: `tests/test_cenet_clean_target.py`, `tests/test_dreamwaq_amp_cfg.py`, `tests/test_dreamwaq_checkpoint_history.py`.

## Acceptance

Timestamped history `[95,96,97,98,99,100]` yields CENet `[95..99]` and actor current `100`. Policy corruption cannot change the clean reconstruction target. Learned CENet input remains 225D and actor core input remains 64D. A joint velocity change of 2 rad/s over 0.02 s yields 100 rad/s squared before joint summation. Existing saved models and TensorBoard events remain intact; no training process remains running.
