# AMP MLP Numerical Anomaly Diagnostics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Capture the first numerical failure in the pure MLP AMP training path with enough context to identify and fix the root cause instead of only reporting the final `NaN/Inf`.

**Architecture:** Extend the existing `AMPMLPPPO` diagnostics with a small reusable collector that records tensor summaries, per-environment offenders, recent events, thresholds, and first-failure payloads. Instrument the actor/critic rollout, PPO batch/loss path, per-layer gradients and optimizer state, while keeping the AMP discriminator as a separate diagnostic path. The runner writes an atomic `anomaly.json` before the existing `failure.json` and stops at the first detected anomaly.

**Tech Stack:** Python 3.11, PyTorch, rsl_rl 1.0.2, pytest, JSONL/TensorBoard.

---

### Task 1: Add a testable numerical trace collector

**Files:**
- Create: `gogo-learn/gogo_learn/amp_mlp/numerical_diagnostics.py`
- Test: `gogo-learn/tests/test_amp_mlp_numerical_diagnostics.py`

- [x] **Step 1: Write failing tests** for tensor summaries, environment offender selection, threshold detection, first-anomaly retention, bounded ring-buffer retention, and JSON-safe scalar conversion.

- [x] **Step 2: Run the focused tests and verify they fail** because the collector module and exception do not exist.

- [x] **Step 3: Implement the minimal collector** with:
  - `NumericalAnomalyError(FloatingPointError)` carrying a structured event;
  - `NumericalTraceCollector(thresholds, ring_size, enabled, raise_on_anomaly)`;
  - `record(label, tensor, threshold=None, env_ids=None, metadata=None, include_values_on_anomaly=True)`;
  - per-tensor finite/NaN/Inf/min/max/mean/abs-max counts;
  - top environment indices and offending vector values for the first anomaly;
  - a bounded event ring buffer and immutable `first_anomaly` payload;
  - `snapshot()` and `scalars()` methods that never emit non-JSON finite values.

- [x] **Step 4: Run the focused tests and verify they pass.**

- [x] **Step 5: Include** the collector and tests in the final implementation commit.

### Task 2: Instrument the standard MLP rollout and PPO update path

**Files:**
- Modify: `gogo-learn/gogo_learn/amp_mlp/amp_rsl_rl.py`
- Modify: `gogo-learn/tests/test_amp_mlp_path.py`

- [x] **Step 1: Add failing integration tests** that prove the algorithm records actor mean/std/action/value/log-prob, returns/advantages/ratio/loss, per-layer gradient summaries, and stops before `optimizer.step()` when a threshold or non-finite value is found.

- [x] **Step 2: Run those tests and verify the new assertions fail** with the current aggregate-only diagnostics.

- [x] **Step 3: Integrate the collector into `AMPMLPPPO`** without changing finite training behavior:
  - construct thresholds from `GOGO_MLP_DIAG_*` environment variables;
  - record policy/critic observations, `last_action`, action delta, actor outputs, critic outputs, rewards, returns, advantages, log-probabilities, ratios, PPO losses, AMP logits/loss, and gradient penalty;
  - record actor/critic parameters by stable `named_parameters()` names before update;
  - record each parameter gradient by stable name after backward and before clipping;
  - record gradient clipping result, optimizer learning rate, and Adam state summaries before and after `optimizer.step()`;
  - preserve the existing `error_if_nonfinite=True` guard and raise `NumericalAnomalyError` earlier when the first bad tensor is observed;
  - keep raw policy action, `last_action`, processed action if exposed by extras, and action delta as separate labels;
  - keep AMP discriminator diagnostics separate from the actor/critic MLP diagnostics.

- [x] **Step 4: Run the integration tests and verify they pass.**

- [x] **Step 5: Include** the rollout/update instrumentation in the final implementation commit.

### Task 3: Persist the first-failure artifact and improve runtime logging

**Files:**
- Modify: `gogo-learn/gogo_learn/amp_mlp/amp_rsl_rl.py`
- Modify: `gogo-learn/tests/test_amp_mlp_path.py`

- [x] **Step 1: Add failing tests** for atomic `anomaly.json`, `action_trace.jsonl`, failure classification (`nonfinite_tensor`, `threshold_exceeded`, `gradient_norm_overflow`), and TensorBoard diagnostic scalars.

- [x] **Step 2: Run the tests and verify they fail** because only `failure.json`/`diagnostics.jsonl` currently exist.

- [x] **Step 3: Implement runner persistence**:
  - write `anomaly.json` immediately when `NumericalAnomalyError` is raised;
  - include iteration, rollout step, update batch, learning rate, source label, threshold, observed value, environment IDs, affected vectors, parameter/layer details, optimizer state summary, and recent ring-buffer events;
  - write with a temporary file followed by `os.replace` and `allow_nan=False`;
  - retain `failure.json` and `failure.log`, adding the anomaly path and classification;
  - add TensorBoard scalars for MLP input/action/value/return/advantage maxima, gradient max/L2, optimizer learning rate, and affected environment count;
  - continue writing normal `diagnostics.jsonl` at iteration boundaries.

- [x] **Step 4: Run the tests and verify they pass.**

- [x] **Step 5: Include** the persistence and root-cause classification in the final implementation commit.

### Task 4: Run regression checks and reproduce the failure boundary

**Files:**
- No production files; inspect generated artifacts under the run log directory.

- [x] **Step 1: Run focused unit tests**:
  `D:\NVIDIA\env_isaaclab\Scripts\python.exe -m pytest gogo-learn/tests/test_amp_mlp_numerical_diagnostics.py gogo-learn/tests/test_amp_mlp_path.py -q`

- [x] **Step 2: Run the existing AMP MLP smoke/contract tests** and fix only regressions caused by this change.

- [x] **Step 3: Launch a short headless continuation from `model_1400.pt`** with diagnostics enabled and a bounded iteration count. Do not disable anomaly stopping. Capture the first `anomaly.json` and compare its source label to the previously observed iteration-1432 failure.

- [x] **Step 4: Inspect the artifact and classify the root cause** as one of: abnormal environment/observation input, raw action feedback amplification, processed-action mismatch, critic/return/advantage explosion, actor output/std explosion, per-layer gradient explosion, optimizer-state corruption, or separate AMP discriminator failure.

- [x] **Step 5: Run targeted whitespace checks, review only files changed by this task, and commit the final implementation.**
