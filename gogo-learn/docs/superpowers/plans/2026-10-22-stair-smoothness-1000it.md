# A1 Stair Smoothness Continuation Implementation Plan

> Execute inline in the existing linked worktree; the user authorized adjusting the three reward settings and continuing for1000 iterations.

**Goal:** Resume model_50995 with XY std0.25, XY weight2.0 and action-rate weight-0.02 for1000 additional iterations.

**Architecture:** Reuse the verified contact1s experiment scripts with experiment-local Hydra overrides. Preserve all learning and curriculum state in a separate run; leave shared production reward code unchanged.

**Tech Stack:** IsaacLab, PyTorch, PowerShell, TensorBoard, existing unittest checks.

- [x] Verify original1500 iterations ended normally at50995, policy/AMP parameters are finite, and no trainer or interactive inference occupies the GPU.
- [x] Inspect the saved reward configuration and existing action-rate/XY tracking implementations. Choose XY std0.25, weight2.0 and action-rate weight-0.02 under the user's authorization.
- [x] Prepare experiment.json and scripts in outputs/2026-10-22/from_model50995_terrain75complex_std025_tracking200_actionrate020_task08_amp02_1000it_20261022. Keep full-state resume,1000 iterations and final51994.
- [x] Parse PowerShell scripts and dry-run the launch and inference. Confirm only the four authorized reward fields differ; run existing reward-profile, contact-timer and curriculum-reset checks.
- [x] Start training once, verify exact source checkpoint and restored optimizer/AMP/terrain/command state in startup logs.
- [x] Compare saved env.yaml/agent.yaml with the source; allow only XY weight/std/std_y, action_rate_l2 weight, log directory and run metadata. Confirm finite policy/critic/AMP tensors, increasing optimizer counters and at least two real event steps.
- [x] Start TensorBoard6057, verify HTTP scalar tags/steps and open the filtered URL in Codex. Dry-run the exact-run inference wrapper against a saved checkpoint and provide the complete manual-control command.

No new reward functions or production code are required. Existing implementations are checked through actual saved configuration and resumed training; no tests that merely mirror the parameter literals are added.

