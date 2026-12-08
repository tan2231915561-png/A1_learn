# Bounded rough continuation

The user authorized restarting training after restoring the bounded rough terrain, with task/AMP 0.8/0.2, stronger angular velocity penalty, and 1500 additional updates. Resume the verified final model_56490.pt. Use ang_vel_xy_l2=-0.30 (previously -0.25). Keep feet_air_time disabled, linear weight 2.48832, X/Y std 0.20, all other rewards, dynamics, AMP coefficient 0.5, optimizer settings and curricula unchanged.

Register separate train/play tasks that inherit the existing continuation configurations and replace only random_rough with HfCurriculumRoughTerrainCfg. Preserve its proportion, dimensions, mesh resolution, border and slope threshold. Reuse the existing bounded bilinear generator: signed amplitude 1–5 cm by difficulty, 20 cm coarse samples. Do not inherit TerrainRecovery's unrelated actuator or command changes. Inference must select the new play task explicitly.

Configuration regression tests compare each new task to its parent with random_rough removed. Existing generator tests check bounded heights and nonvertical mesh surfaces. Training startup checks saved configuration differences, finite tensors, restored terrain/command curricula, optimizer growth, actor/critic/CENet/discriminator changes and live event steps. These checks establish correct wiring and training health; persistent contact jitter still needs observation with the trained policy.

Run exactly 1500 updates labeled 56490..57989. Preserve source and all models. Guard against duplicate trainers and source checksum mismatch. Show a new filtered TensorBoard only after HTTP scalar data is visible. A quiet completion monitor may verify completion and stop itself; it must never restart training or change rewards.
