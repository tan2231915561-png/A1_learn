# AMP on/off training management

The user requests one AMP enable/disable choice and explicitly requires that
disabling the reward also disables AMP training. After verification, continue
the latest completed experiment checkpoint for 7500 iterations with AMP off.

Expose `-AmpMode On|Off` on the flat and terrain training launchers, defaulting
to On for compatibility. Persist the corresponding `algorithm.amp_enabled`
configuration in agent.yaml and an environment flag in env.yaml. Off uses the
full task reward (task=1, AMP=0), bypasses discriminator inference/loss,
normalizer updates, expert sampling and replay allocation/writes. Policy,
critic and CENet continue to train. Disable expert reset and terminal AMP state
capture in this mode; the AMP observation group can be omitted.

Keep frozen discriminator/normalizer weights and the existing shared optimizer
parameter-group layout for checkpoint compatibility. Frozen discriminator
parameters have no gradients and Adam never updates their weights or moments.
An Off checkpoint can therefore resume with On and restore its frozen AMP
branch. Replay contents were never checkpointed and refill only when On.

Continue model_26498.pt with 4096 environments, 75% flat, 200 columns,
terrain_stumble025_tracking120 rewards, existing hip symmetry and command
settings. Preserve PPO/CENet optimizer, network, command and exact per-env
terrain curriculum states; do not strip or resample curriculum on this resume.
This experiment changes AMP participation and the corresponding pure-task
reward scale only. Keep per-terrain metrics and complex-only aggregate levels.

Verify real PPO updates under Off, exact task rewards, unchanged frozen AMP
weights/normalizer/Adam moments and AMP update counter, On compatibility, real
PowerShell dry-run choices, and a short real simulator run before long training.
Provide a dedicated TensorBoard and CPU-compute single-dog inference command.
