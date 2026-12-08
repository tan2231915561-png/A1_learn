# GO2 Height and Command Curriculum Implementation Plan

> **For agentic workers:** Execute the already approved changes in the existing worktree, with focused tests before implementation.

**Goal:** Use GO2's absolute height cost and reward-driven command expansion in the A1 DreamWaQ AMP terrain task.

**Architecture:** Calibrated profiles use a finite local terrain height error with weight -5 and target 0.314. A stateful IsaacLab curriculum accumulates completed-episode tracking rewards and checks them once per maximum episode duration; the AMP runner saves its command ranges and progress.

**Tech Stack:** Python, PyTorch, IsaacLab curriculum/reward managers, unittest, PowerShell.

## Approved Behavior

- Height: -5 * abs(local terrain-relative height - 0.314), with the existing shared AMP height estimator and invalid-ray handling. Keep the legacy reward tag for log continuity. Other reward profiles retain their existing height shape.
- Terrain command start: x [-0.6, 0.8], y [-0.3, 0.3], yaw [-1.1, 1.1].
- Linear tracking >80% expands x by 0.2 per side, bounded by [-1, 2]. Angular tracking >85% expands yaw by 0.2 per side, bounded by [-1.5, 1.5]. Do not expand y.
- Compare episode reward sums divided by maximum episode seconds and reward weight. This matches GO2's early-failure accounting and includes IsaacLab's dt scaling.
- Accumulate asynchronous completed episodes over an update window. Ignore construction resets and update at most once per maximum episode duration.
- Log current bounds and normalized tracking scores under Curriculum/command_velocity. Save/restore progress independently of optimizer loading. Old checkpoints start at the configured initial bounds.
- Disable command expansion in play and fixed-command diagnostics. Keep AMP mixture, terrain level rules, RSI, motor settings and other penalties unchanged.

## Tasks

- [x] Add failing reward-shape, invalid-ray, curriculum cadence/threshold/cap, configuration and checkpoint tests.
- [x] Implement finite L1 height and calibrated-profile wiring.
- [x] Implement reward-driven command curriculum and terrain configuration.
- [x] Preserve command curriculum in AMP checkpoints and disable it in play/fixed-command paths.
- [x] Run focused CPU and IsaacLab config/runtime checks; inspect the final diff.

## Validation

- 32 focused CPU tests and 31 IsaacLab configuration/manager tests pass.
- The real RewardManager/CurriculumManager integration test verifies weighted dt normalization, pre-reset reward access and curriculum logging.
- Independent review identified profile normalization and final trial-profile override inconsistencies; both were reproduced with failing tests and fixed.
- The terrain training launcher passes DryRun with the latest checkpoint. No new training was launched.
- The final diff passes the Windows CRLF-aware whitespace check.
