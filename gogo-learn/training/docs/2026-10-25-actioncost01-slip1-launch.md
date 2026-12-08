# Lower action penalties continuation

User requested stopping training and lowering action-rate and action-smoothness
penalty coefficients to magnitude0.01 before retraining. The existing continuation
launcher now sets both explicitly to-0.01. Action-rate was-0.03; smoothness was-0.02.
Sliding penalty stays-1.0. Implementation commit: `e2feb64f33b42ff9c613722698f284850260c645`.

Stopped prior trainer process tree141460 after archiving code
and copying/verifying latest complete checkpoint63060. Backup:
`C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn\outputs\backups\actioncost01_slip1_20261025_022248`. ZIP integrity, checkpoint load, finite model weights and copy hash
checked. Source: `C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn\logs\rsl_rl\gogo_a1_pace_dreamwaq_amp_continuation_v0\2026-10-25_01-53-12_from62700_contactslip1_headingfix_flat50_task08amp1_4096env_500it_20261025\model_63060.pt`.
SHA256: `6f6d27283cc249b126ea247a24674854bc605a2a5e2917d2019b886ff3c3b526`. Code before change: `84f2d61d281d4f55ba1c704af1faa79cc52c9932`.

Run: `2026-10-25_02-23-30_from63060_actioncost01_slip1_heading_flat50_task08amp1_4096env_500it_20261025`.
Launcher PID142772; TensorBoard launcher PID141344, port6080.
4096 environments,500 additional iterations; expected final model63559. Task0.8 /
AMP1, internal AMP coefficient0.5. Flat50%, other mixed terrain proportions,
commands and mixed-only heading retained. Slip threshold5N, deadband0.03m/s,
complex scale0.25, recovery/push gates, airtime, clearance, disabled hip terms and
actuator/observation contracts retained.

PowerShell syntax parse and exact launcher dry-run passed. Comparison against the
previous launch found only resume source and the two requested action weights
changed. Actual saved config diff contains those two weights plus log/run paths;
slip weight remains-1.0. No new reward formula or gait constraint was introduced.

Startup audit passed at `2026-10-25T02:25:33.014790+08:00`: checkpoint63080,
live event step63085, 184 finite saved tensors.
Actor, critic, CENet and AMP discriminator weights advanced. PPO/AMP Adam steps
806020->806440; CENet steps806020->806440, both matching21
resumed updates. Terrain and command curriculum restore confirmed without
incompatible optimizer reset. All227 scalar tags finite; nonzero
slip cost and heading feedback recorded. stderr empty. Startup correctness does
not establish improved gait or disturbance robustness. Audit/launch metadata:
`outputs/2026-10-25/from63060_actioncost01_slip1_heading_flat50_task08amp1_4096env_500it_20261025`.

[TensorBoard](http://127.0.0.1:6080/?darkMode=true#scalars&regexInput=%5E2026-10-25_02-23-30_from63060_actioncost01_slip1_heading_flat50_task08amp1_4096env_500it_20261025)
Verified actual run scalar tags/points over HTTP before opening in Codex.

Latest checkpoint from this exact run; one A1, held WASD, CPU physics/policy and GPU
rendering, with explicit editable command limits:

```powershell
& "D:/A1_DreamWaq/My_unitree_go2_gym/outputs/a1_training_actioncost01_slip1_20261025/infer_latest.ps1" -TerrainPreset flat -MinX -0.6 -MaxX 0.6 -MaxY 0.3 -MaxYaw 2
```

Use `mixed` instead of `flat` for complex terrain. Helper dry-run verified exact
run selection and CPU device. No GUI inference or scheduled monitoring started.
