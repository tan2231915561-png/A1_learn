# Training diagnostics throughput

User approved the three proposed optimizations and a 200-iteration same-checkpoint comparison. Preserve the existing 4096-environment, 75%-flat task-only experiment, physics, rewards, commands, terrain progression, optimizer and CENet. Do not change user inference sessions.

Cache the static terrain column/family mapping, vectorize level histograms, and transfer the complete metric vector to CPU together. Preserve reset-time sampling and per-family names; do not decimate statistics or change the curriculum. Aggregate episode metrics on their source devices and give TensorBoard CPU numbers once per iteration, bypassing RSL-RL's repeated GPU concatenation. Batch finite-check results per device; keep every existing check boundary and report individual bad tensors on failure.

Keep a baseline/optimized diagnostics switch for controlled comparison. Start both 200-it runs from one verified checkpoint, seed42, same saved learning/curriculum state. Measure event wall times after warmup, excluding checkpoint-save transitions separately; also report collection/update timing. Verify all metric tags, terrain fractions, optimizer state, finite losses and task-only operation. Adopt the optimized run only after correctness and throughput checks; otherwise resume the baseline implementation. Continue toward the original final iteration33997, never another fresh7500.

Existing unrelated worktree edits remain untouched. No external RSL-RL runtime modifications.
