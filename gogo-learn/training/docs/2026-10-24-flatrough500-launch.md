# Failed initial flat/rough mesh trial

This run is stopped and its checkpoints must not be used for continuation.
Run:2026-10-24_20-44-54_from_model62379_flat30_rough70_task1_amp1_1024env_500it_20261024.
Source62379 remains intact and backed up. Original200-column configuration generated
1400roughheightfield tiles; PhysX reported cooking failure and could not create the
terrain triangle mesh. Robots fell; verticalvelocity/height rewards and value losses
became abnormal. The initial finite-checkpoint/config audit was insufficient.

Correction:bound FlatRough to20columns(6flat/14rough), leaving per-tile roughgeometry
unchanged, and restart from original62379. Existing grid-shape resume resamples terrain
meanlevel for10x20; optimizer/state contracts remain. Verification must reject mesh
cooking failures and require healthy completed episodes/verticalmotion/height, in
addition to finitecheckpoint and actual config/reward validation.
