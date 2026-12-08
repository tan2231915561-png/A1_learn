# A1 Flat AMP Pure-MLP Replacement Plan

## Objective

Add an isolated A1 AMP training path that keeps the existing flat AMP
environment and its observation/31D AMP contracts, but replaces the
DreamWaQ/CENet actor-critic with the installed rsl_rl standard `ActorCritic`
MLP. The existing DreamWaQ task IDs, classes, checkpoint format, and launch
behavior must remain unchanged.

## Scope Boundaries

- Reuse `GogoA1PaceDreamWaQAMPContinuationFlatEnvCfg` unchanged.
- Keep the existing `policy` observation group, including its current flattened
  history input, and keep the existing `critic` observation group.
- Keep AMP state packing, terminal-state correction, expert reset probability,
  abnormal-frame filtering, merged actual-state dataset, and replay semantics.
- Add a new AMP algorithm and runner instead of editing `DreamWaQAMPPPO` or
  `DreamWaQAMPOnPolicyRunner`.
- Add only flat pure-MLP task IDs and configuration classes.
- Start with a 300-iteration flat reference-parity smoke run. Do not start a
  long or terrain run until the smoke run has produced checkpoints and logs.

## Files To Add

1. `gogo_learn/amp_mlp/__init__.py`
   - Export `AMPMLPPPO` and `AMPMLPOnPolicyRunner`.

2. `gogo_learn/amp_mlp/amp_rsl_rl.py`
   - Implement `AMPMLPPPO` on top of installed rsl_rl `PPO`.
   - Preserve standard rollout/storage/PPO behavior.
   - Add additive AMP reward, 31D replay insertion, terminal correction,
     reference MSE discriminator loss, gradient penalty, AMP normalizer update,
     and AMP metrics.
   - Use one Adam optimizer with actor/critic/std, discriminator trunk
     `weight_decay=1e-4`, and discriminator head `weight_decay=1e-2`.
   - Apply PPO global gradient clipping only to policy parameters; do not put
     discriminator parameters in that clipping call.
   - Implement AMP reset helpers and complete AMP checkpoint state.
   - Implement a runner subclass that saves/loads AMP state in addition to the
     standard rsl_rl checkpoint fields.

## Files To Modify

1. `isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py`
   - Add `GogoA1AMPMLPAlgorithmCfg` with additive `task + amp` reward,
     `amp_reward_coef=0.5`, merged 31D manifest, `amp_time_step=0.02`, and
     300-iteration flat smoke defaults.
   - Add `GogoA1PaceAMPMLPFlatRunnerCfg` using `class_name="AMPMLPOnPolicyRunner"`
     and standard `RslRlPpoActorCriticCfg` with `[512, 256, 128]` actor and
     critic hidden dimensions.
   - Add a play-compatible flat runner config with the same policy contract.

2. `isaaclab_ext/a1_locomotion/__init__.py`
   - Add a separate registration function that injects only `AMPMLPPPO` and
     `AMPMLPOnPolicyRunner` into the installed rsl_rl runner module.
   - Register `Gogo-A1-PACE-AMP-MLP-Flat-v0` and
     `Gogo-A1-PACE-AMP-MLP-Flat-Play-v0` against the existing flat AMP env.
   - Do not edit or rename existing DreamWaQ task registrations.

3. `training/isaaclab_train.py`
   - Add one runner-construction branch for `AMPMLPOnPolicyRunner`.
   - Leave existing `OnPolicyRunner`, DreamWaQ, and distillation branches
     unchanged.

## Test-Driven Verification

1. Add `tests/test_amp_mlp_path.py` with tests for:
   - new module import and exported classes;
   - standard `ActorCritic` policy construction from the existing policy/critic
     observation groups, with no CENet/VAE fields;
   - additive reward and 31D AMP transition behavior;
   - one synthetic rollout/update changing discriminator parameters and
     producing finite AMP metrics;
   - AMP state save/load restoring discriminator, normalizer, and replay;
   - new task/runner registration while old DreamWaQ registration remains.

2. Run the new test before implementation and record the expected RED failure.

3. Implement the new files and modifications until the focused tests pass.

4. Run source/compile checks and the existing AMP contract tests:

   ```powershell
   $env:PYTHONPATH="D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\runtime\rsl_rl_3_0_1;D:\A1_DreamWaq\My_unitree_go2_gym"
   & "D:\NVIDIA\env_isaaclab\Scripts\python.exe" -m pytest tests/test_amp_mlp_path.py tests/test_amp_terminal_contract.py
   & "D:\NVIDIA\env_isaaclab\Scripts\python.exe" -m compileall gogo_learn/amp_mlp isaaclab_ext/a1_locomotion training/isaaclab_train.py
   ```

5. Launch a flat headless smoke run using the new task, merged actual-state
   manifest, abnormal-frame filtering, 4096 environments, seed 42, and
   `--max_iterations 300`. Verify the process reaches at least one checkpoint,
   the checkpoint contains AMP state, and TensorBoard contains AMP loss and
   accuracy scalars.

## Acceptance Criteria

- Existing DreamWaQ source files are unchanged by the new path.
- New flat task constructs standard rsl_rl `ActorCritic`, not DreamWaQ CENet.
- Actor/critic input comes from the existing observation groups without env
  or history changes.
- AMP reward is exactly additive and uses coefficient 0.5 and 0.02 seconds.
- AMP discriminator updates, AMP normalizer updates, and replay insertion all
  occur in the synthetic update test.
- AMP state is present in new checkpoints and loadable.
- Flat smoke training runs at least one full iteration and writes the new AMP
  metrics/checkpoint before any long training is proposed.

