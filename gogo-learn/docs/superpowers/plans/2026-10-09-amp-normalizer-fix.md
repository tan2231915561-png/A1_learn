# AMP Normalizer Fix Implementation Plan

**Goal:** Match GO2 AMP running variance semantics and run a 500-iteration flat comparison from model_21599.

**Architecture:** Store mean, pure variance and count in float64. Add epsilon only to the normalization denominator and return the input dtype. Version the saved normalizer state and reject legacy statistics unless the AMP branch is explicitly rebuilt. Keep actor, critic, CENet, PPO/CENet Adam state and the existing reward/control configuration.

**Tech Stack:** PyTorch, pytest, IsaacLab, bundled RSL-RL 3.0.1, TensorBoard.

## Tasks

- [x] Add failing tests for constant inputs, batch partition invariance, reference moments, state round trips and legacy-state rejection.
- [x] Implement pure variance and versioned checkpoint loading in `gogo_learn/dreamwaq/amp_style.py`; run `python -m pytest tests/test_amp_normalizer_regression.py -q`.
- [x] Add rollout summary metrics and make explicit AMP rebuilding clear discriminator Adam state while preserving PPO/CENet state; test those contracts.
- [x] Run AMP regression and integration tests with the bundled RSL-RL runtime and inspect the final diff.
- [x] Launch from `model_21599.pt`, 1024 environments, 500 iterations, save every 100, plane, task/AMP 0.1/0.9, height target 0.314, clearance disabled, expert reset probability 0.85, new recorded dataset and global random expert sampling.
- [x] Verify the initial checkpoint preserved DreamWaQ/PPO/CENet state and rebuilt AMP, and verify fresh TensorBoard events and stable normalizer statistics.

## Experiment Controls

Do not change command ranges, reward weights, discriminator architecture, gradient penalty, timestep, policy noise, learning-rate schedule or PACE dynamics. Keep physical expert-frame filtering enabled. Reinitialize discriminator, AMP normalizer and replay; clear only the discriminator parameters' Adam moments. Stop the old GUI inference process before allocating the training simulation.

## Acceptance

Constant-input normalization remains near sqrt(epsilon), irrespective of update count. Batched moments agree with the GO2 formula. Legacy mean/std-only state cannot silently resume AMP training. The new initial checkpoint exactly retains policy and PPO/CENet optimizer tensors, with fresh discriminator and no discriminator Adam moments. TensorBoard reports weighted task/style rewards, height and velocity summaries, and normalizer standard deviations. A healthy start is required; completing all 500 iterations is a subsequent experiment result, not proof of convergence.
