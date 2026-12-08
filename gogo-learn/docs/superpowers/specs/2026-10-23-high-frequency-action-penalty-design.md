# Stronger action oscillation penalties

The user requests stronger penalties for high-frequency trembling and explicitly forbids automatically enabling scheduled tasks. Delete the previous completion heartbeat and create no replacement.

Change only action_smoothness (the squared second action difference) from -0.01 to -0.02 and action_rate_l2 from -0.02 to -0.03. Keep angular XY -0.30, task/AMP0.8/0.2 and all other rewards, bounded rough, optimizer and sampling settings. This increases the cost of rapid action reversals and consecutive action jumps; actual contact-induced jitter improvement remains to be observed.

Stop only the exact current RunName trainer. Preserve its latest fully saved finite checkpoint and validate its continuous events. Resume all policy/CENet/optimizer/AMP and terrain/command curriculum state from that checkpoint for the remaining portion of the existing1500 effective saved update budget. Do not allocate another1500. Account for the repeated numeric resume label across segments. Verify saved configuration differences, fresh events, first new numeric checkpoint and tensor/optimizer updates before handing off TensorBoard and an inference command. No GUI inference, no model deletion, no unrelated commits.
