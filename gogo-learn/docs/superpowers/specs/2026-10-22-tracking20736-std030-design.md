# A1 stricter XY tracking continuation

User requested a larger velocity reward and std0.30, then selected1500 additional iterations. Apply the existing20% linear-weight increment:1.728 to2.0736. Set XY std and std_y0.35 to0.30. This makes zero-velocity reward for a0.4m/s command lower even with the larger coefficient, while increasing the reward near the command.

Resume original final model47997 directly. Preserve all PPO/CENet/AMP optimizer and normalizer states, terrain and command curricula,75% complex terrain,4096 environments, AMP training, task/style0.8/0.2, AMP coefficient0.5, batch24576, replay1000000. Keep yaw std0.5, yaw weight0.5 and stumble-0.125. No other reward or shared source changes.

Use per-experiment Hydra overrides. Start one headless trainer; retain the user's teleop window. Verify saved YAML differs only in requested XY reward settings and run/budget metadata; verify restored states and increasing finite event steps. Expected final checkpoint49496. Provide verified TensorBoard6055 and a CPU manual-control latest-model inference command.

Design self-review: requirements and budget are explicit, source model is immutable, no unrelated edits or extra training budget.
