# Threefold contact-slip continuation

User requested increasing only the current sliding/dragging penalty threefold and
retraining. Existing opt-in launcher supports this directly; no runtime source
changes were needed. Code at launch: `4e54c0dd365642733158b67f35972e97a2909699`.

Stopped the identified prior trainer process tree139596 after backing up the code
and latest complete checkpoint62280. Backup directory:
`C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn\outputs\backups\contact_slip3x_20261025_012505`. ZIP integrity, checkpoint loading and copy SHA256 checked.
Source: `C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn\logs\rsl_rl\gogo_a1_pace_dreamwaq_amp_continuation_v0\2026-10-25_00-49-21_from61878_contactslip01_headingfix_flat50_task08amp1_4096env_500it_20261025\model_62280.pt`.
SHA256: `fcf6e826ce20bb99ad718fb36009aef13bcb616cd7cb4afe470afb81573f0a7a`.

New run: `2026-10-25_01-25-42_from62280_contactslip03_headingfix_flat50_task08amp1_4096env_500it_20261025`.
Launcher PID128200; TensorBoard launcher PID138184. 4096 environments,
500 additional updates, expected final model62779. Task0.8 / AMP1, internal AMP
coefficient0.5. Flat50%, other mixed terrains proportional; simple x[-2,2],
complex x[-1,1.2], lateral[-.3,.3], yaw[-2,2]. Pure command family preservation and
mixed-only heading retained.

Only reward change: `pace_foot_slide.weight=-0.1 -> -0.3`.
Current Fz>5N, speed deadband0.03m/s, complex scale0.25 and reset/posture/push
recovery gates retained. Action-rate weight-0.03 and action-smoothness weight-0.02
retained. Airtime, clearance, hip objectives, actuator/observation contracts and
all remaining settings retained. Launcher dry-run compared against the prior
launch: only source checkpoint and slip weight differ in environment overrides.
Actual saved env configuration differs only in log directory and slip weight;
agent configuration differs only in run name.

Startup audit passed at `2026-10-25T01:27:46.347031+08:00`: checkpoint62300,
live event step62307, 184 finite saved tensors.
Actor, critic, CENet and AMP discriminator parameters advanced. Both Adam step
counters790380->790800 match21 resumed updates. Terrain and command curriculum
restore confirmed, without incompatible optimizer reset. All227
scalar tags finite; nonzero slip costs and heading feedback recorded. stderr was
empty. Audit and launch metadata are under `outputs/2026-10-25/from62280_contactslip03_headingfix_flat50_task08amp1_4096env_500it_20261025`.
This confirms startup, not improved gait or preserved disturbance robustness.

[TensorBoard](http://127.0.0.1:6078/?darkMode=true#scalars&regexInput=%5E2026-10-25_01-25-42_from62280_contactslip03_headingfix_flat50_task08amp1_4096env_500it_20261025)
Actual run scalar tags and points verified over HTTP before opening in Codex.

Latest checkpoint from this exact run, one dog, CPU physics/policy, GPU rendering:

```powershell
& "D:/A1_DreamWaq/My_unitree_go2_gym/outputs/a1_training_contact_slip3x_20261025/infer_latest.ps1" -TerrainPreset flat -MinX -0.6 -MaxX 0.6 -MaxY 0.3 -MaxYaw 2
```

Use `mixed` instead of `flat` for complex terrain. Helper dry-run verified exact
run selection, CPU device and editable speed bounds. No GUI inference or scheduled
monitoring was started.
