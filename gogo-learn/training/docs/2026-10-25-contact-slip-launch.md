# Contact-slip and pure-command continuation

User approved a small slip-penalty pilot from the latest completed model. The
chronologically latest source is model61878 from
`2026-10-24_23-08-48_from61379_heading_flat50_task08amp1_yaw2_4096env_500it_20261024`.
Source SHA256: `f2ce6c3df06860f13c470a59363930ae19defd55cc8603db0d109d67517cc462`.
Code archive of d8d4deb and a hash-verified checkpoint copy are in
`outputs/backups/contact_slip_from61878_20261025/`.

Implementation commit: `0249ebe`. Independent read-only review found no critical
or important issues. Actual IsaacLab configuration/command tests and PyTorch
reward tests passed: 86 tests and 25 subtests. Red-stage heading/opt-in and missing
reward failures were observed before implementation. PowerShell syntax and the
exact launcher dry-run passed. Existing isolated branch retained.

Run: `2026-10-25_00-49-21_from61878_contactslip01_headingfix_flat50_task08amp1_4096env_500it_20261025`.
Launcher PID139596; TensorBoard launcher PID129352, port6077. No trainer was active
before launch. 4096 environments, 500 additional updates, expected final model62377.
Independent task weight0.8 / AMP style weight1.0, internal discriminator
coefficient0.5. Flat50%, other terrain proportions retained proportionally.
Simple terrain x[-2,2], complex x[-1,1.2], lateral[-.3,.3], yaw[-2,2].

Only mixed command category5 is eligible for heading feedback. Five direct
families retain their sampled commands through parent updates. Category
probabilities, heading gain0.5 and 10s refresh are unchanged. This changes the
effective training command distribution compared with the previous all-heading
implementation, intentionally preserving pure lateral/yaw coverage.

New opt-in `pace_foot_slide` weight-0.1 sums the four feet's excess world planar
speed above0.03m/s under current vertical force>5N. Standing/deadband commands are
excluded; stable flat/random-rough scale1, complex terrain scale0.25. Existing
reset/posture/vertical-motion/push recovery gate releases the cost; commanded yaw
is not instability. Clearance formula, airtime, actuator/observation contracts and
disabled hip objectives are retained. Config diff against source contains only
log/run paths and the new slip reward; heading eligibility is in source code.

Startup audit is saved alongside `launch.json` in
`outputs/2026-10-25/from61878_contactslip01_headingfix_flat50_task08amp1_4096env_500it_20261025/`.
The audit checks advancing finite actor/critic/CENet/AMP states, preserved Adam
steps, restored terrain/command curricula, expected config diff and actual scalar
events. This combined heading-fix/slip pilot does not isolate slip's causal effect;
startup correctness does not establish gait improvement or terrain robustness.

Audit passed at2026-10-25T00:52:53+08:00: saved checkpoint61900, live events61913,
184 finite saved tensors. Actor, critic, CENet and discriminator weights advanced;
PPO/AMP and CENet Adam steps782320->782780 exactly match23 resumed updates.
Exact terrain restore (mean level6.1262) and velocity curriculum restore confirmed.
No incompatible optimizer reset, simulator exception or mesh cooking failure was
reported. All227 scalar tags were finite; completed episodes recorded nonzero
slip cost and active heading feedback. Latest HTTP slip scalar at61913 was
-0.00218373. Early heading fractions vary with the small number of completed
episodes and do not yet estimate the eventual mixed-category fraction.

[TensorBoard](http://127.0.0.1:6077/?darkMode=true#scalars&regexInput=%5E2026-10-25_00-49-21_from61878_contactslip01_headingfix_flat50_task08amp1_4096env_500it_20261025)
Actual run tags and scalar points were verified over HTTP before opening in Codex.

Latest checkpoint in this exact run, one A1, held WASD, CPU physics/policy and GPU
rendering; speed bounds are explicit and editable:

```powershell
& "D:/A1_DreamWaq/My_unitree_go2_gym/outputs/a1_training_contact_slip_20261025/infer_latest.ps1" -TerrainPreset flat -MinX -0.6 -MaxX 0.6 -MaxY 0.3 -MaxYaw 2
```

Use `-TerrainPreset mixed` for mixed terrain. Helper dry-run verified exact run
selection and CPU device. No GUI inference or scheduled monitoring was started.
