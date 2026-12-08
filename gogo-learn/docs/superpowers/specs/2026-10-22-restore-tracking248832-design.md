# Restore XY reward weight from original50995

The user explicitly restores the linear-velocity reward weight to2.48832 and requests1000 new iterations from original model_50995.pt. Keep XY std0.25 and action-rate weight-0.02 introduced in the preceding experiment. This supersedes that experiment without deleting its outputs or resuming its newer checkpoints.

Use a new exact-run directory and TensorBoard6058. Preserve the original50995 optimizer/CENet/AMP and curriculum states,4096 environments,75% complex terrain, task/AMP0.8/0.2 and continuous base-contact1s. Final expected iteration51994. The saved configuration must differ from original50995 only in XY std/std_y and action-rate weight, plus logging/run metadata. No shared reward-code changes.

Verify parser/dry-run, finite source/saved checkpoints, real training progress and policy/critic/CENet/discriminator updates. Provide a clickable filtered TensorBoard and full manual-control inference command.
