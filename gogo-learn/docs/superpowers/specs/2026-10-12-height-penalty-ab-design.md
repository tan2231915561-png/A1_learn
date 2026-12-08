# Height penalty comparison

The user approved a paired short training comparison of height weights -100 and
-25, keeping the terrain-relative squared error and target height 0.314 m.

Use the same latest complete checkpoint of the current model_20097 continuation
for both arms. Restore policy, critic, CENet, all saved optimizer and AMP states,
and the exact 1024-environment terrain curriculum. Replay contents are not saved
by the existing checkpoint format; both arms refill an empty replay identically.
Use seed 42, 1024 environments, 200 updates per arm, task/AMP 0.9/0.1, and the
existing motor, data, command ranges, rewards, and randomization. Run sequentially
while the main run is paused; afterward resume its remaining original updates
with weight -100. Do not modify production defaults.

Compare training motion metrics rather than rewarding B for a cheaper objective.
Evaluate both checkpoints and the common initial checkpoint on identical generated
terrains, levels 1/4/7, nominal dynamics, deterministic actions, and +0.5 m/s.
Measure 4 m crossing, falls, forward error, lateral and vertical velocity RMS,
roll/pitch, height error, foot widths and body contacts. Use first episodes and
retire measurements after crossing/failure. Report subgroup sample sizes and
survivor bias. One training seed and 200 updates are preliminary evidence only.

Save reproducible scripts, launch metadata, TensorBoard events, model files,
evaluation JSON, and a comparison report. Provide filtered TensorBoard links and
complete single-dog WASD inference commands for the resulting checkpoints.
