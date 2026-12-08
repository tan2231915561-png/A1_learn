# Model60880 heading / flat50 continuation

Started 2026-10-24 22:22:23 Asia/Shanghai; code commit ab87e80.
Run: `2026-10-24_22-22-23_from60880_heading_flat50_task08amp07_yaw2_4096env_500it_20261024`.
4096 environments, seed42, 500 additional PPO updates; expected final model61379.
Exact source is model60880 in the 15:46:41 task08/amp07 run, not another same-number
checkpoint. SHA256: `41cc31f373ac0d5ccb167b11e8e51e2ebdf4655e9b372730564bd792ae39b222`.
Code/source backup: `outputs/backups/heading_flat50_from60880_20261024/`.

Independent task/AMP weights: 0.8/0.7. Internal AMP coefficient remains0.5.
These are coefficients, not measured contribution percentages.
Flat=50%; upward and downward stair families each17.5%; boxes5%; bounded random
rough5%; each slope direction2.5%. Each stair family retains its 70/30 fixed/variable
tread split. Terrain10x200; actual flat environments2048/4096.
The change from1024 to4096 restores terrain levels around source mean6.7646484375
(mode=resampled), not the full original environment/level distribution.

Heading targets uniform[-pi,pi], gain0.5, 10-second refresh, all non-standing
categories use native IsaacLab wrapped heading feedback. Linear category sampling
and simple terrain vx[-2,2] retained. Yaw clipping and curriculum limits are[-2,2],
preserved on resume instead of overwritten by source[-1.5,1.5]. The0.5 gain
limits heading-generated rates to pi/2 even though clipping permits2rad/s.

Validation: expected red tests (6 missing-feature failures); green70tests plus31
subtests. Actual IsaacLab parent feedback/wrap/clamp/standing/partialIDs verified.
Independent code review: no blocking findings. Heading-active telemetry is an
average over environments finishing episodes, not an all-environment time average.
Startup audit passed2026-10-24T22:26:44+08:00 at checkpoint60920 / latest event60930:
184finite tensors; actor/critic/CENet/discriminator changed; both PPO/CENet Adam
steps762320->763140; weighted reward components sum to final reward; source
observation/critic/AMP-data contracts match; all other saved environment differences
restricted to requested environment count, terrain proportions and heading settings.
No collision cooking errors; completed full episodes observed. This validates
startup correctness; final gait performance is not yet evaluated.

[TensorBoard](http://127.0.0.1:6075/?darkMode=true#scalars&regexInput=%5E2026-10-24_22-22-23_from60880_heading_flat50_task08amp07_yaw2_4096env_500it_20261024)
HTTP verified226scalar tags including active heading feedback; opened in Codex.

Infer this run's latest checkpoint only (one dog, CPU policy/physics, GPU rendering):

```powershell
& "D:/A1_DreamWaq/My_unitree_go2_gym/outputs/a1_training_heading_flat50_20261024/infer_latest.ps1" -TerrainPreset flat -MinX -0.6 -MaxX 0.6 -MaxY 0.3 -MaxYaw 2
```

Use `-TerrainPreset mixed` to inspect complex terrain with the same checkpoint.
Manual inference commands directly specify velocities; training heading targets
are not applied over held-key commands. No automatic scheduling or completion
monitoring was created.
