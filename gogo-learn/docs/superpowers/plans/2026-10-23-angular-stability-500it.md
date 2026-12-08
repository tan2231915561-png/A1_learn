# A1 Angular Stability500 Iteration Plan

Execute inline in the existing worktree under the user's explicit approval for ang_vel_xy_l2=-0.20 and500 iterations. Reuse established experiment scripts, with no production code edits.

- [x] Confirm completed source model52993 and its verified checksum; no trainer is running. Preserve the user's CPU manual inference.
- [x] Prepare a separate outputs/2026-10-23 experiment, source52993, final53492, reward override ang_vel_xy_l2=-0.20 and TensorBoard6060.
- [x] Parse PowerShell scripts and dry-run launch, checking500 iterations and retained configuration.
- [x] Launch once; verify source and exact terrain/command curriculum restoration.
- [x] Check saved env/agent differences, finite saved tensors, optimizer progress and policy/critic/CENet/discriminator updates.
- [x] Verify TensorBoard HTTP scalar tags/steps, open filtered URL in Codex, dry-run latest manual inference, and provide full command.

Parameter-only change to an existing tested reward requires no new tests that mirror literals. Validate actual startup configuration and training state; do not broaden changes or stop user inference.

