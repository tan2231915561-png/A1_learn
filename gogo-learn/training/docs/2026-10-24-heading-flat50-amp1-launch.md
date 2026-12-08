# Latest heading / flat50 continuation, AMP weight1

User request: raise the independent AMP coefficient from0.7 to1 and resume the
latest checkpoint. Retain task0.8 and the previous4096environments /500updates.

Previous run completed all500updates, ending at model61379. Source:
`logs/rsl_rl/gogo_a1_pace_dreamwaq_amp_continuation_v0/2026-10-24_22-22-23_from60880_heading_flat50_task08amp07_yaw2_4096env_500it_20261024/model_61379.pt`.
SHA256: `7b02de7aba7552bf9489edd6df62432f0e825aa85872b951c5a7775c261e4d30`.
Tracked code and source copied/verified in
`outputs/backups/heading_flat50_from61379_amp1_20261024/` before launch.

New run: `2026-10-24_23-08-48_from61379_heading_flat50_task08amp1_yaw2_4096env_500it_20261024`.
4096environments,500additionalupdates; expected final model61878.
Independent task weight0.8 and AMP weight1.0. Internal discriminator coefficient
remains0.5. Heading and all terrain, motor, observation and reward terms retained.
No active trainer existed before launch. Code at launch99af4a3; runtime wrapperPID138100.

Audit passed2026-10-24T23:13:25+08:00: checkpoint61420, latest event61431,
184finite tensors, actor/critic/CENet/discriminator parameters advanced. Both
PPO and CENet Adam steps772320->773160. Exact terrain curriculum restore and
velocity curriculum restore confirmed. Configuration diff from source contains
only log/run paths and amp_style_reward_weight0.7->1.0. Weighted components sum
to the final reward. Heading active in actual completed episodes; no mesh cooking
or fatal errors; full20second episodes observed. This is startup validation,
not an evaluation of final gait quality. No implementation changes required.

[TensorBoard](http://127.0.0.1:6076/?darkMode=true#scalars&regexInput=%5E2026-10-24_23-08-48_from61379_heading_flat50_task08amp1_yaw2_4096env_500it_20261024)
Verified226scalar tags over HTTP and opened the actual run in Codex.

Latest checkpoint inference (CPU, one dog, GPU rendering):

```powershell
& "D:/A1_DreamWaq/My_unitree_go2_gym/outputs/a1_training_heading_flat50_amp1_20261024/infer_latest.ps1" -TerrainPreset flat -MinX -0.6 -MaxX 0.6 -MaxY 0.3 -MaxYaw 2
```

Use mixed instead of flat for complex terrain. Helper dry-run verified exact run
selection; no GUI inference or scheduled completion monitoring created.
