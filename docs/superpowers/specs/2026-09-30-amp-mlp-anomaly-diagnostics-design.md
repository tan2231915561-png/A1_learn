# AMP MLP Anomaly Diagnostics Design

## Status

Approved design for implementation after user review. This change is diagnostic-first: it must not change rewards, observations, action processing, optimizer behavior, or checkpoint loading during normal finite training.

## Problem

The continuation run from `model_1400.pt` terminated at iteration 1432 after a small number of environments developed rapidly growing policy observations and actions. The current aggregate diagnostics show the final overflow, but do not identify the first affected rollout step, observation component, raw-versus-processed action path, or the exact environment transition that caused the amplification.

## Goals

1. Capture the first abnormal action/observation event before it contaminates later history frames.
2. Distinguish raw policy actions, action-manager actions, processed/clipped actions, and action observations.
3. Attribute abnormal values to environment IDs and, where available, observation terms and history slots.
4. Persist a compact JSON snapshot that can be inspected after an early stop.
5. Preserve current training behavior when all values remain within finite, reasonable ranges.

## Non-goals

- Do not clamp actions or observations in this phase.
- Do not change reward weights, AMP mixing, expert initialization, replay behavior, learning-rate adaptation, or network architecture.
- Do not silently continue after an anomaly; the purpose of this run is to capture a reproducible failure boundary.

## Runtime Design

### 1. Trace collector

Add a small, testable trace utility under `gogo_learn/amp_mlp/` that records tensor summaries without retaining full rollout tensors. Each summary contains:

- shape and dtype;
- finite, NaN, positive-infinity, and negative-infinity counts;
- min, max, mean, absolute maximum;
- top environment IDs by absolute maximum;
- for the first anomaly, the full per-environment vector for the top affected IDs.

The collector is enabled by default for AMP MLP runs and can be disabled with `GOGO_NUMERICAL_DIAGNOSTICS=0`.

### 2. Action-path tracing

At every environment step, record separately:

- policy-sampled action before environment processing;
- `env.action_manager.action` / raw action-manager input;
- action-term processed action after scale and physical clipping;
- action delta from the previous step;
- `last_action` values that are inserted into policy and critic observations.

The implementation must use read-only accessors and must not change the action sent to the simulator.

### 3. Observation tracing

Record the concatenated policy/critic observations plus the available observation-term boundaries. For the DreamWaQ observation contract, explicitly label:

- base angular velocity;
- projected gravity;
- velocity commands;
- relative joint position;
- relative joint velocity;
- last action;
- history length and history slot.

If a manager API cannot expose term boundaries without changing behavior, record the flat tensor, configured term sizes, and history metadata so the feature index can still be decoded offline.

### 4. Early anomaly stop

Before the next simulator step and before PPO update, evaluate configurable thresholds:

- action absolute maximum: default `32.0`;
- policy/critic observation absolute maximum: default `32.0`;
- AMP state absolute maximum: default `64.0`;
- action delta absolute maximum: default `32.0`;
- non-finite values: always anomalous.

Thresholds are configured through environment variables and are diagnostic guards, not clipping limits. When triggered, write `anomaly.json` containing:

- run name, iteration, rollout step, update batch, and learning rate;
- threshold and observed value;
- affected environment IDs;
- raw/processed/action-observation summaries;
- observation term and history metadata;
- current commands, done flags, rewards, AMP state, and last action for affected environments;
- recent trace records from a bounded ring buffer.

Then raise a dedicated `AMPAnomalyError`, allowing the existing runner failure path to write `failure.json` and terminate cleanly.

### 5. Persistent logs

Keep the existing `diagnostics.jsonl` and TensorBoard diagnostics. Add:

- `action_trace.jsonl`: one compact record per diagnostic sampling point;
- `anomaly.json`: first anomaly snapshot, written atomically;
- TensorBoard scalars for raw action max, processed action max, action-observation max, action delta max, and affected-environment count.

The trace cadence is configurable; default is every rollout step for aggregate summaries and every step for the bounded ring buffer around a detected anomaly.

## Error Handling

- A non-finite tensor must fail before it reaches `loss.backward()`.
- A finite but over-threshold action/observation must fail at the earliest point where it is observed.
- Failure reports must distinguish `nonfinite_tensor`, `threshold_exceeded`, and `gradient_norm_overflow`.
- The existing `error_if_nonfinite=True` gradient guard remains enabled.
- JSON output must use `allow_nan=False`; if serialization fails, write a plain-text fallback beside `anomaly.json`.

## Test Plan

1. Unit test tensor summaries, top environment selection, threshold detection, and bounded ring-buffer behavior.
2. Unit test that raw and processed action traces remain distinct when action processing scales or clips values.
3. Unit test observation layout metadata for the DreamWaQ policy history contract.
4. Unit test that anomaly detection raises before optimizer stepping and writes `anomaly.json`.
5. Run existing AMP MLP path, deployment, and runtime smoke tests.
6. Launch a 100--200 iteration headless continuation from `model_1400.pt` with diagnostics enabled and inspect the first anomaly snapshot.

## Acceptance Criteria

- Normal finite rollouts produce no behavior change and continue to write TensorBoard data.
- A synthetic oversized raw action is detected with its environment ID and action-observation history location.
- The short continuation either completes without anomaly or stops at the first abnormal transition with a usable `anomaly.json` and `failure.json`.
- The result identifies whether the first abnormal value originates in the policy output, raw action feedback, processed simulator action, environment observation, or PPO update.
