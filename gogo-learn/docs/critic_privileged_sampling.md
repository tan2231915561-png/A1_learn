# A1 261D critic and sampled CENet

The opt-in terrain tasks append 26 privileged inputs to the existing 235D
critic prefix. The 45D actor observation, five past CENet frames, online
normalizers, 31D AMP state, rewards, commands, terrain curriculum and A1 motor
model retain their previous definitions. Terrain expert-state initialization
is disabled. The default new runners use task 0.9 / AMP 0.1, with AMP reward
coefficient 0.5.

| Zero-based slice | Information |
| --- | --- |
| 0:235 | Existing clean proprioception/command 45D, velocity 3D, terrain scan 187D |
| 235:236 | Mean actual static friction over collision shapes |
| 236:237 | Mean actual restitution over collision shapes |
| 237:249 | Actual actuator stiffness / nominal fitted stiffness, native articulation joint order |
| 249:261 | Actual actuator damping / nominal fitted damping, same joint order |

Go2 uses one shared friction/restitution value per environment. A1 still
randomizes materials per collision shape, with distinct static and dynamic
friction. The two scalar material summaries do not represent every material;
this change aligns the information categories and dimensions without changing
A1's physical randomization. Material summaries refresh after randomization,
so normal stepping does not copy PhysX material properties from CPU to GPU.
Explicit PACE actuator gains are read from the actuator, not the zero gains
used to disable the implicit PhysX drives.

## Two migration stages

1. `Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-v0` uses a 261D critic and
   the original deterministic CENet actor path.
2. `Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-Sampled-v0` additionally
   samples both the 3D velocity code and 16D context during training. Inference
   uses their means. The 35-output CENet head becomes 38 outputs by inserting
   three velocity log-variance rows. New rows have zero weights and bias -5
   (initial standard deviation approximately 0.082 in normalized velocity units).

Migration retains old critic columns and normalization statistics, sets new
columns to zero and initializes new normalizer dimensions to mean 0/variance 1.
The stored normalizer sample count is retained; new dimensions initially use
those neutral statistics and subsequently adapt using the existing online
normalization. Actor means, AMP discriminator/normalizer state and curriculum
state are preserved. Both derived files require optimizer reset. Sources are
never overwritten and unsupported observation layouts are rejected.

Sampled actor codes are stored alongside rollout transitions and reused when
evaluating PPO action likelihoods. CENet retains its separate optimizer and
auxiliary loss. This replay handling is an A1 implementation detail; it avoids
resampling the actor code for an already collected action.

Current derived files (local artifacts, not tracked by Git):

```text
outputs/migrations/2026-10-16_critic261/critic_only/model_38500.pt
outputs/migrations/2026-10-16_critic261/sampled/model_38500.pt
```

Each file has a neighboring `.migration.json` report. The original
`2026-10-14_23-25-49_from_model21095_terrain_no_rsi_task09_amp01_continue20000it_20261014/model_38500.pt`
remains intact. Migration checks strict loading, deterministic action parity
and value parity (within float32 accumulation tolerance). This does not measure
post-training locomotion quality.

## Commands

Run commands from the `gogo-learn` directory in PowerShell. Stage one:

```powershell
.\training\start_amp_privileged_continuation.ps1 `
  -Checkpoint .\outputs\migrations\2026-10-16_critic261\critic_only\model_38500.pt `
  -Stage critic -Iterations 500 -NumEnvs 1024
```

For stage two, migrate the chosen stage-one training checkpoint with
`training/migrate_privileged_checkpoint.py --sample-encoding`, then use
`-Stage sampled` with the resulting file. The already created sampled
checkpoint starts directly from the original model_38500 policy.

Inference (one A1 on a plane, held WASD keys):

```powershell
.\training\start_dreamwaq_flat_wasd.ps1 `
  -Checkpoint .\outputs\migrations\2026-10-16_critic261\sampled\model_38500.pt
```

Passing an exact run directory selects its latest numeric checkpoint. Embedded
metadata configures critic dimensions and sampled velocity-head structure
before inference creates the model. Use `-DryRun` on either PowerShell launcher
to inspect commands without starting a process. Every actual training launch
must still provide its exact TensorBoard run link and executable inference
command, as required by `training/AGENTS.md`.

Legacy checkpoints such as `model_20097.pt` do not embed their history metadata.
Migration recovers it from the source run's `params/agent.yaml`. This checkpoint
uses five source frames with `history_includes_current=False`, rather than the
six-frame source used by newer checkpoints. Inference restores the embedded
source timing. Training explicitly retains the corrected task timing: six
source frames, five past CENet frames, and a clean current reconstruction
target. The existing 225D CENet and 64D actor input weights remain compatible,
although switching the temporal semantics can require adaptation.

The privileged tasks inherit the validated Go2-zero-offset terrain recovery
configuration: physical self-collision, foot-clearance weight -0.5, reported
PACE torque, startup zero offsets within ±0.035 radians, curriculum rough
terrain and episode-long rough-terrain traversal commands. Flat commands still
resample every 5–10 seconds. The latest L1 height penalty -5, command expansion
and disabled rough-terrain expert-state initialization remain enabled. The
launcher explicitly selects the clearance-enabled calibrated reward profile.
Use `Gogo-A1-PACE-DreamWaQ-AMP-Privileged-Play-v0` for the matching plane
inference environment; it enables self-collision and uses nominal zero offset.

## Validation

CPU tests: `test_privileged_checkpoint_migration.py`,
`test_privileged_observations.py`, existing history/clean-target/model tests.
IsaacLab configuration: `test_privileged_critic_cfg.py`.
Real simulator: set `GOGO_PRIVILEGED_SMOKE_STAGE=critic_only` or `sampled` and
run `test_privileged_runtime.py` in a fresh pytest process for each stage;
the test uses four terrain environments, checks actual material/gain
values, steps the migrated policy eight times, and performs one finite PPO
update. It writes no training checkpoint or TensorBoard run.

Validation completed on 2026-10-16: 100 tests and 17 subtests passed; both
simulator stages passed their finite rollout/update checks. The migrated actor
inference outputs and sampled model's scripted outputs matched exactly. The
critic-only migration's largest float32 value difference was approximately
1e-5. Independent review found and verified the fix for material cache refresh
when restoring into legacy play configurations. These checks establish loading
and numerical compatibility; they do not replace longer gait evaluation.
