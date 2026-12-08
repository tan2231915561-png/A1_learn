# Model62379 flat/rough500 grid20 continuation

Started2026-10-24 20:49:34 Asia/Shanghai from original62379, after stopping the initial
failedmesh200-columntrial. Code e2b68dd.34tests+18subtests passed; independent review
validated reducedmesh and meanlevelrestore. Failedtrialmodels must not be used.

SourceSHA256 d934fd00288817d2905d450aaf261ef4ffc4d30fc9d25d6b46756ce66ade3aae.
Budget500updates/1024environments; expectedfinal62878; task1+AMP1 with internalcoef0.5.
Onlyflat30%+boundedrough70%:10rows/20cols,6flatcols/14roughcols; actual308flat/716roughenvs.
Per-tile roughness/resolution unchanged. Bothfamilies use simple-terrain vx[-2,2].
Grid10x200→10x20 restores sourceglobalmeanlevel6.36328125 viaresampled levels6/7;
does not preserve original0..9distribution. PPO/CENet optimizers and AMP state continue.
Other environment/reward/actuator/observation config matches source.

Run:logs/rsl_rl/gogo_a1_pace_dreamwaq_amp_continuation_v0/2026-10-24_20-49-34_from62379_flat30rough70_task1amp1_grid20_500it_20261024.
Logs/manifest/audit:outputs/2026-10-24/from62379_flat30rough70_task1amp1_grid20_500it_20261024.
Handoff:D:/A1_DreamWaq/My_unitree_go2_gym/outputs/a1_training_flatrough500_20261024.
Backup:outputs/backups/flatrough500_20261024.
No scheduledmonitoring. Startup correctness is not evidence of improved gait.

[TensorBoard](http://127.0.0.1:6074/?darkMode=true#scalars&regexInput=%5E2026-10-24_20-49-34_from62379_flat30rough70_task1amp1_grid20_500it_20261024)

```powershell
& "D:/A1_DreamWaq/My_unitree_go2_gym/outputs/a1_training_flatrough500_20261024/infer_latest.ps1" -TerrainPreset flat -MinX -0.6 -MaxX 0.6 -MaxY 0.3 -MaxYaw 1.3
```

Use TerrainPreset rough to inspect bounded rough. Helper selects latest model in this run only.

Completed-episode startup audit passed2026-10-24T20:52:43.913689+08:00 on62420;184finite tensors, actor/critic/CENet/AMP updated. Adam792320→793160. No meshcookingfailure; first47updates log plausible height and verticalmotion, completedepisodes. Actual141scalar tags verifiedoverHTTP.
