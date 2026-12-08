# A1 no-airtime task0.6/AMP0.4 continuation plan

> Execute inline using executing-plans under the user-approved exact configuration.

**Goal:** Resume model_54991.pt for1500 updates with task0.6/AMP0.4 and no feet_air_time.

**Architecture:** Reuse established per-experiment launch/verification/TensorBoard/inference scripts in an isolated output directory; no production code changes. Preserve every other source setting and all restorable learning/curriculum state.

**Tech Stack:** PowerShell, Python, IsaacLab, RSL-RL, PyTorch, TensorBoard.

- [x] Confirm user scope, correct source54991, source completion/hash, existing linked worktree and no active trainer.
- [x] Prepare experiment.json, guarded launch, verification scripts, exact-run inference and TensorBoard6063.
- [x] Validate script parsing, dry-run configuration, source finite state and existing reward checks.
- [x] Launch exactly one1500-update segment from54991.
- [x] Verify actual env/agent configuration, curriculum restoration, finite checkpoint, learner updates and event advancement.
- [x] Verify/open TensorBoard6063 and provide executable inference command.
- [x] Register quiet completion follow-up limited to this experiment.
- [x] After training exits, verify exactly1500 events54991..56490 and final finite model_56490.pt; record completion and pause follow-up.

Verified on2026-10-23: trainer exited, exactly1500 continuous log/event updates through56490, all184 saved tensors and scalar events finite, AMP enabled/training enabled, task/AMP0.6/0.4 and feet_air_time disabled. Completion follow-up is PAUSED. The user's subsequent stop request blocks further training; no replacement was launched. Rough-contact configuration audit is recorded in the experiment's rough_contact_stop_audit.json. It identifies the current public random_uniform_terrain path versus the earlier isolated bounded/bilinear recovery generator; physical penetration has not yet been reproduced or diagnosed.
