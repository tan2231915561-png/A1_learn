# A1 velocity std and AMP mixture continuation

User authorized 7500 additional training iterations after tightening velocity rewards and changing task/AMP to 0.8/0.2. Resume original model40499 from the completed previous run. Set XY std/std_y to 0.35 (previously 0.5) through per-run Hydra overrides; leave yaw std 0.5. Preserve the 1.728 XY weight, -0.125 stumble, 60% complex terrain, 4096 environments, optimizer/CENet/discriminator and both curricula. AMP remains enabled, coefficient 0.5, batch24576, replay1000000. No new reward terms or shared training code changes. Expected final label 47998 for 7500 actual updates.

Validate source tensors, dry-run launch, saved env/agent differences, resumed optimizer and AMP steps, exact initial terrain levels/types, command ranges, live finite scalar growth and current-run TensorBoard HTTP. Provide full inference command with bounded speed controls; do not interrupt user teleop.
