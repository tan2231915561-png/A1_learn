# A1 privileged critic and sampled encoding

**Goal:** Add the 26 Go2 privileged input categories and sampled velocity/context encoding while retaining the existing A1 policy.

**Architecture:** Keep the existing 235 critic inputs as a prefix, append mean static material friction, mean restitution, 12 proportional-gain multipliers and 12 derivative-gain multipliers. Read actual randomized properties; cache material summaries after startup randomization. New explicitly registered tasks select deterministic or sampled encoding. Existing tasks/checkpoints retain their contracts. Actor inputs, normalization, rewards, AMP mixture, terrain and reset rules stay as configured for A1.

**Tech stack:** PyTorch, TensorDict, IsaacLab, pytest, PowerShell.

The user's instruction approves completing the critic inputs followed by sampled encoding. Migration copies the old critic columns/statistics, zeroes the new columns, and preserves subsequent layers. Sampling migration adds three velocity log-variance outputs with zero weights and bias -5; all old mean/context outputs are copied by meaning. Inference still uses means. Preserve AMP and curriculum states, reset incompatible optimizer states, and write separate derived checkpoints without modifying the source. The two scalar material features summarize A1's per-shape materials; they do not encode every surface's material or change randomization.

- [x] Write and run failing tests for strict migration, unchanged inference/value outputs, material/gain observation values, sampling and PPO replay.
- [x] Add privileged observation helpers and explicitly registered train/play task configurations; verify 261 critic dimensions and 270 policy-history dimensions in IsaacLab.
- [x] Implement pure checkpoint migration, metadata persistence and inference configuration restoration; reject unsupported shapes and unsafe optimizer resume.
- [x] Preserve each sampled actor code in rollout storage so PPO evaluates recorded actions with the same code rather than fresh encoding noise.
- [x] Add a migration CLI and training launcher for each stage, preserving task/AMP 0.9/0.1 and no terrain RSI; document executable inference commands.
- [x] Run focused CPU tests and an IsaacLab finite-step/PPO smoke check, migrate model_38500 into both derived checkpoints, compare predictions, review changes and report limitations. Do not begin another long training run as part of this implementation.

Validation commands use D:/NVIDIA/env_isaaclab/Scripts/python.exe and the configured rsl_rl_3_0_1 runtime. Tests must show actor inference parity and critic value parity before any training, sampled encoding variation during training, deterministic inference, and equal replay log probabilities with unchanged weights. New checkpoint metadata must round-trip through save/play. Full environment validation must confirm observations reflect actual simulator material/actuator properties and all values/actions are finite.

Results: 100 tests and 17 subtests passed. Both real-simulator stages used four terrain environments, eight control steps and a finite PPO update. Each stage must use a fresh process because IsaacSim scene reconstruction stalled when running both in one process. New gain inputs matched actuator/nominal ratios (observed ranges approximately 0.901..1.099 and 0.901..1.099). Material inputs matched actual simulator properties. Real model_38500 migration action difference was 0 in both stages; critic-only value difference was approximately 1e-5 (float32), sampled-stage value difference was 0. Scripted sampled-policy inference difference was 0. The independent review found a play material-cache invalidation issue; a regression test reproduced it, the shared configuration helper fixed it, and the reviewer confirmed resolution. No remaining scoped review findings. No new long training run was started.
