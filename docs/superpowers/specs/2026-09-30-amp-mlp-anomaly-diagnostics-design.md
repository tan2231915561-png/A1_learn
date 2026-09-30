# AMP MLP Numerical Anomaly Diagnostics Design

## Status

Revised draft after user clarification. The current training path is a standard flattened-observation `ActorCritic` MLP plus a separate AMP discriminator; it is not a DreamWaQ CENet/VAE/latent-network training path. This change is diagnostic-first: it must not change rewards, observations, action processing, optimizer behavior, or checkpoint loading during normal finite training.

## Problem

The continuation run from `model_1400.pt` terminated at iteration 1432 after a small number of environments developed rapidly growing values in the standard MLP rollout path. The current aggregate diagnostics show the final overflow, but do not identify the first affected rollout step, MLP input component, actor output, critic/return path, or the exact environment transition that caused the amplification.

The active policy is the ordinary `ActorCritic` MLP with actor and critic hidden sizes `[512, 256, 128]`. The AMP discriminator is a separate MLP with hidden sizes `[1024, 512]`; its values are logged as a separate control path and must not be described as a DreamWaQ network.

## Goals

1. Capture the first abnormal action/observation event before it contaminates later history frames.
2. Distinguish raw policy actions, action-manager actions, processed/clipped actions, and action observations.
3. Trace the standard MLP forward and PPO update path: actor mean, actor standard deviation, sampled action, critic value, returns, advantages, log-probability ratio, losses, parameters, gradients, and optimizer state.
4. Attribute abnormal values to environment IDs and, where available, flat observation terms and history slots.
5. Persist a compact JSON snapshot that can be inspected after an early stop.
6. Preserve current training behavior when all values remain finite and within reasonable ranges.

## Non-goals

- Do not clamp actions or observations in this phase.
- Do not change reward weights, AMP mixing, expert initialization, replay behavior, learning-rate adaptation, or network architecture.
- Do not add or restore a DreamWaQ CENet, VAE, latent state, or any other DreamWaQ-specific network.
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

### 3. Standard MLP input tracing

Record the flattened policy and critic input vectors plus the available observation-term boundaries. These are ordinary MLP inputs; no DreamWaQ encoder or latent state is involved. Explicitly label:

- base angular velocity;
- projected gravity;
- velocity commands;
- relative joint position;
- relative joint velocity;
- last action;
- history length and history slot.

If a manager API cannot expose term boundaries without changing behavior, record the flat tensor, configured term sizes, and history metadata so the feature index can still be decoded offline.

### 4. MLP forward and PPO update tracing

At the first abnormal value, capture the following in order so the source of the overflow can be located:

- actor input, actor mean, actor log standard deviation, action standard deviation, sampled action, and action log probability;
- critic input and critic value;
- rollout rewards, returns, advantages, old log probability, new log probability, probability ratio, clipped ratio, and PPO losses;
- every actor/critic parameter tensor and gradient tensor summary, including per-layer name and shape;
- optimizer learning rate, moment statistics when available, and the parameter value immediately before and after the optimizer step;
- AMP discriminator inputs, logits, loss, gradients, and optimizer state as a separate diagnostic path.

The instrumentation must identify whether the first non-finite or over-threshold value appears in the MLP input, actor output, critic output, PPO batch/advantage computation, loss, gradient, or optimizer update.

### 5. Early anomaly stop

At each rollout step and before each PPO optimizer update, evaluate configurable thresholds:

- actor mean, sampled action, and action delta absolute maximum: default `32.0`;
- policy/critic MLP input absolute maximum: default `32.0`;
- critic value, return, advantage, log probability, ratio, and loss: non-finite by default, with optional finite-value thresholds;
- AMP discriminator state absolute maximum: default `64.0`, recorded as a separate control metric;
- non-finite values: always anomalous.

Thresholds are configured through environment variables and are diagnostic guards, not clipping limits. When triggered, write `anomaly.json` containing:

- run name, iteration, rollout step, update batch, and learning rate;
- threshold and observed value;
- affected environment IDs;
- raw/processed/action-observation summaries;
- observation term and history metadata;
- current commands, done flags, rewards, AMP state, and last action for affected environments;
- actor/critic layer, parameter, gradient, and optimizer summaries;
- recent trace records from a bounded ring buffer.

Then raise a dedicated `AMPMLPAnomalyError`, allowing the existing runner failure path to write `failure.json` and terminate cleanly.

### 6. Persistent logs

Keep the existing `diagnostics.jsonl` and TensorBoard diagnostics. Add:

- `action_trace.jsonl`: one compact record per diagnostic sampling point;
- `anomaly.json`: first anomaly snapshot, written atomically;
- TensorBoard scalars for raw action max, processed action max, MLP input max, actor mean/std max, critic value max, advantage max, gradient norm/max, optimizer learning rate, and affected-environment count.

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
3. Unit test standard flattened MLP input layout metadata and history-slot decoding.
4. Unit test that anomaly detection raises before optimizer stepping and writes `anomaly.json`.
5. Run existing AMP MLP path, deployment, and runtime smoke tests.
6. Launch a 100--200 iteration headless continuation from `model_1400.pt` with diagnostics enabled and inspect the first anomaly snapshot.

## Acceptance Criteria

- Normal finite rollouts produce no behavior change and continue to write TensorBoard data.
- A synthetic oversized raw action is detected with its environment ID and action-observation history location.
- The short continuation either completes without anomaly or stops at the first abnormal transition with a usable `anomaly.json` and `failure.json`.
- The result identifies whether the first abnormal value originates in the MLP input, actor output, raw action feedback, processed simulator action, critic/return/advantage path, loss, gradient, optimizer update, or the separate AMP discriminator path.
