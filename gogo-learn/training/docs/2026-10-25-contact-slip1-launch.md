# Contact-slip weight1 continuation

User requested stopping the current training, increasing the sliding/dragging
penalty magnitude to1, and training500 more iterations. Only reward change:
`pace_foot_slide.weight=-0.3 -> -1.0`. Existing opt-in launcher used explicitly;
no runtime source changes. Code at launch: `25885e32a4bbb89fab2daadaa26f313990ffa693`.

Stopped prior trainer process tree128200 after verifying a
code archive and latest complete checkpoint62700. Backup:
`C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn\outputs\backups\contact_slip1_20261025_015242`. ZIP integrity, checkpoint load, finite model weights and copied
checkpoint SHA256 all checked. Source: `C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn\logs\rsl_rl\gogo_a1_pace_dreamwaq_amp_continuation_v0\2026-10-25_01-25-42_from62280_contactslip03_headingfix_flat50_task08amp1_4096env_500it_20261025\model_62700.pt`.
SHA256: `7a41f21c48d934cc5d10ddf5af357f0f05ef9c61c21deb167ede8f27243145dd`.

New run: `2026-10-25_01-53-12_from62700_contactslip1_headingfix_flat50_task08amp1_4096env_500it_20261025`.
Launcher PID141460, TensorBoard launcher PID123720. 4096 environments,
500 additional updates; expected final model63199. Task0.8 / AMP1, internal
AMP coefficient0.5, flat50% with other terrain proportions retained, yaw[-2,2],
existing command-family/heading behavior. Contact threshold5N, speed deadband
0.03m/s, complex scale0.25 and posture/push recovery gates retained. Action-rate
weight-0.03, action-smoothness weight-0.02, airtime, clearance, disabled hip
objectives and actuator/observation contracts retained.

Dry-run diff against prior launch contained only resume source and slip weight
in runtime overrides. Actual saved config diff contains only slip weight and
log/run paths. Startup audit passed at `2026-10-25T01:55:15.510620+08:00`:
checkpoint62720, live event step62723,
184 finite saved tensors. Actor, critic, CENet and AMP
discriminator parameters advanced. PPO/AMP Adam steps798800->799220;
CENet steps798800->799220; both match21 resumed updates.
Terrain and command curricula restored without incompatible optimizer reset.
All227 scalar tags finite; nonzero slip costs and heading feedback
recorded. stderr empty at verification. Startup evidence is not a final gait or
robustness evaluation. Audit and launch metadata: `outputs/2026-10-25/from62700_contactslip1_headingfix_flat50_task08amp1_4096env_500it_20261025`.

[TensorBoard](http://127.0.0.1:6079/?darkMode=true#scalars&regexInput=%5E2026-10-25_01-53-12_from62700_contactslip1_headingfix_flat50_task08amp1_4096env_500it_20261025)
Actual run tags/scalars verified over HTTP before opening in Codex.

Latest checkpoint in this exact run; one A1, held WASD, CPU physics/policy with
GPU rendering and editable speed bounds:

```powershell
& "D:/A1_DreamWaq/My_unitree_go2_gym/outputs/a1_training_contact_slip1_20261025/infer_latest.ps1" -TerrainPreset flat -MinX -0.6 -MaxX 0.6 -MaxY 0.3 -MaxYaw 2
```

Use `mixed` instead of `flat` for complex terrain. Helper dry-run verified exact
run/model selection and CPU device. No GUI inference or scheduled monitoring
was started.
