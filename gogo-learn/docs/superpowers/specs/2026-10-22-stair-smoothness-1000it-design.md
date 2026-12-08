# A1 stair smoothness continuation

The user reports falling down stairs and stumbling upstairs and authorizes tighter velocity reward, lower velocity reward weight, a stronger action-rate penalty, and 1000 additional training iterations.

Resume the verified final model_50995.pt from the contact1s experiment. Set XY tracking widths from 0.30 to 0.25, XY reward weight from 2.48832 to 2.0, and action_rate_l2 weight from -0.01 to -0.02. The latter remains the existing sum of squared differences between consecutive actions. These are experiment-local Hydra overrides; no reward implementations or shared profiles change.

Retain 4096 environments, 200 terrain columns, 25% flat and 75% complex terrain with all six complex families. Preserve task/AMP=0.8/0.2, AMP coefficient=0.5, discriminator training, batch24576 and replay1000000. Restore optimizer, CENet, AMP normalizer/discriminator, terrain curriculum and command curriculum. Keep X commands in [-1,1.2], Y in [-0.3,0.3], restored yaw range, yaw reward weight0.5/std0.5, stumble -0.125, hip symmetry disabled, RSI disabled, and continuous trunk-contact termination exceeding1s at1N.

This is a limited training trial, not evidence of improved stair safety. Stronger action smoothing may also delay recovery actions; assess actual stair behavior and fixed-condition evaluation after training. Changed termination semantics mean base-contact rates must not be compared to instantaneous-contact runs as equivalent fall rates.

Create a separate experiment with single-launch safeguards, full resume metadata, an exact-run latest-checkpoint inference wrapper and TensorBoard on6057. Expected iterations are50995..51994 inclusive. Verify saved env/agent configuration differences are restricted to the four authorized reward fields and run metadata; prove event progress and policy/critic, CENet and discriminator updates. Do not launch GUI or change unrelated files.
