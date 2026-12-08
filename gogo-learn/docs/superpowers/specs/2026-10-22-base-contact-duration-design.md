# A1 sustained base contact continuation

User authorization: increase speed reward, terminate after base contact exceeds one second, and add 1500 iterations. Continue the existing A1 worktree and learning state.

Resume the verified final model_49496.pt. Increase only XY tracking weight by the established 20% increment, 2.0736 to 2.48832. Keep XY std=0.3, yaw weight=0.5/std=0.5, task/AMP=0.8/0.2, AMP coefficient=0.5, discriminator training, replay capacity=1000000 and batch=24576. Retain 4096 environments, 200 columns, 25% flat/75% complex terrain, optimizer/CENet/AMP and both curricula.

Use the contact sensor's existing current_contact_time for trunk only. The sensor already updates at 0.002 s, tracks air/contact time, and uses force_threshold=1 N. Termination is current_contact_time > 1.0 s; exactly one second does not terminate. Contact breaks and sensor resets clear the timer. Other bodies and stale force history must not trigger it. The function validates duration and the sensor's timer/force configuration.

Enable this behavior only when GOGO_AMP_BASE_CONTACT_DURATION_S is supplied to an AMP continuation configuration. Without the variable, existing experiments retain their termination. The new run saves the exact function and duration in env.yaml. Manual teleoperation retains its established base-contact-disabled behavior.

Unit tests cover exact boundary, brief contact, interruption, reset, independent environments, trunk selection, stale history, and invalid sensor configuration. A real headless smoke run validates sensor timing, the manager wiring and saved configuration before continuation. Verify only the two authorized configuration changes relative to the source run.

Provide a new experiment folder, inference wrapper, TensorBoard on a free port, and startup verification showing real event progress, policy/discriminator updates and restored curricula. Do not launch GUI inference or modify unrelated worktree changes.
