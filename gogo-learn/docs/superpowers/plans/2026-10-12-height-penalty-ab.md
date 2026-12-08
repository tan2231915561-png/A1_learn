# Height Penalty Comparison Implementation Plan

**Goal:** Test whether weakening the squared height cost improves terrain motion.

**Architecture:** Isolated experiment entrypoints reuse the existing environment,
runner and policy. Only the B arm's configured reward weight changes. No
production source or defaults are changed.

**Tech Stack:** IsaacLab, DreamWaQAMPOnPolicyRunner, PyTorch, TensorBoard.

1. [x] Create experiment entrypoints in outputs/2026-10-12/height_penalty_ab.
2. [x] Validate model_20600 and record the main run resume target, iteration 22096.
3. [x] Pause the main run and run A/B sequentially for 200 updates each.
4. [x] Assert restored states and compare serialized A/B configs for sole weight change.
5. [x] Evaluate source/A/B using paired nominal fixed-terrain episodes.
6. [x] Resume the original -100 run from the completed A checkpoint to iteration 22096,
   retaining the control arm's useful training progress and saved states.
7. [x] Write comparison report and show TensorBoard/inference commands.

Both arms finished 200 updates and saved model_20799. The separate-process fixed
evaluation measured A 147/210 crossings and 3 falls, B 140/210 and 5 falls; upstairs
A 27/30 versus B 20/30. B did not relieve downstairs/box stalls. Global -25 was
not adopted. The main -100 continuation restored A and is running toward 22096;
TensorBoard port6015 showed step20830 with 204 scalar tags, checkpoint20800 finite.

Validation uses real simulator loading, exact tensor/optimizer comparisons,
finite observations/actions/rewards, and paired evaluation. No changes to the
training algorithm are part of this experiment.
