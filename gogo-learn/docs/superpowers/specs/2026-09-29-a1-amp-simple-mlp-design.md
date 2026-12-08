# A1 Pure MLP AMP Training Design

## Goal

Add a reference-style AMP training path for the A1 project that uses a plain
MLP actor and critic instead of the existing DreamWaQ CENet/VAE/history
architecture, without modifying or invalidating the existing DreamWaQ tasks,
checkpoint loaders, inference tasks, or training logs.

## Scope And Compatibility

The implementation is additive. Existing task IDs beginning with
`Gogo-A1-PACE-DreamWaQ` and existing DreamWaQ runner/configuration classes keep
their current behavior. The new path receives separate task IDs, experiment
names, source modules, and tests.

DreamWaQ checkpoints are intentionally incompatible with the new pure-MLP
policy because the actor/critic parameter topology and observation contract are
different. The new training path starts from a fresh MLP checkpoint. A later
compatible MLP checkpoint can be resumed with its actor, critic, PPO optimizer,
AMP discriminator, AMP normalizer, and AMP replay state.

## Reference-Parity Architecture

The new task uses the IsaacLab/rsl_rl standard interfaces:

- Actor: installed rsl_rl `ActorCritic` standard MLP, input observation group
  `policy`, output 12 actions, hidden dimensions `[512, 256, 128]`, ELU
  activation, trainable Gaussian action standard deviation.
- Critic: standard `MLPModel`, input observation group `critic`, output one
  value, hidden dimensions `[512, 256, 128]`.
- Actor input: the existing A1 `policy` observation group is kept unchanged.
  In the flat AMP environment this is the existing six-frame flattened policy
  input (currently 225D for policy and 235D for critic), so no observation producer, history length, or input
  width is changed. The replacement is only the network topology: no CENet,
  VAE, velocity estimator, reconstruction loss, or second optimizer is present.
- Critic input: the existing privileged critic observation group. The critic
  remains asymmetric and can use terrain/domain-randomization information.
- AMP input: the existing 31D state contract, in exactly this order:
  `joint_pos[12] + base_lin_vel[3] + base_ang_vel[3] + joint_vel[12] + base_height[1]`.
- AMP transition: discriminator input is the normalized concatenation of the
  current and next 31D state, producing one scalar logit.

## Training Data And Reset Contract

The new environment reuses the existing `DreamWaQAMPEnv` terminal-state
capture and the merged actual-state 31D manifest. It retains:

- finite/physical expert-frame filtering;
- 85% expert-state reset probability and 15% generic reset probability on flat
  reference initialization;
- command-conditioned expert reset selection where already implemented;
- terminal transition correction so a terminated environment contributes its
  pre-reset AMP state rather than the post-reset state;
- global policy transition replay with no command/terrain gating.

The 31D AMP state remains a separate observation group and is never concatenated
into the actor or critic input.

## AMP Optimization Contract

The new `AMPMLPPPO` extends the installed rsl_rl PPO behavior rather than
copying DreamWaQ code. It keeps the standard PPO rollout/storage lifecycle and
adds:

1. AMP reward calculation during `process_env_step`.
2. AMP transition insertion into the replay buffer.
3. Reference MSE discriminator classification loss with expert target `+1`
   and policy target `-1`.
4. Expert gradient penalty.
5. A single Adam optimizer containing actor, critic, action-std, discriminator
   trunk, and discriminator head groups.
6. Discriminator trunk weight decay `1e-4` and head weight decay `1e-2`.
7. PPO global gradient clipping applied only to actor/critic parameters;
   discriminator gradients are not included in that clip ownership.
8. Adaptive PPO learning rate bounded to `[1e-5, 1e-2]`.
9. AMP metrics written through the normal rsl_rl logger, including loss,
   classification loss, gradient penalty, policy/expert logits, policy/expert
   accuracy, logit standard deviation, and AMP reward statistics.

The initial parity profile uses additive reward semantics:

```text
final_reward = task_reward + amp_reward
amp_reward_coef = 0.5
```

Style matching and command/style-conditioned expert pairing are excluded from
the first implementation. Expert samples are globally drawn from the merged
dataset, matching the reference baseline requested for validation.

## Task And Launcher Surface

Add separate flat-only training and play tasks:

- `Gogo-A1-PACE-AMP-MLP-Flat-v0`
- `Gogo-A1-PACE-AMP-MLP-Flat-Play-v0`

The new runner configuration uses an experiment name containing
`gogo_a1_pace_amp_mlp_v0`, defaults to 300 iterations for the parity smoke
profile, and exposes a long-training configuration without changing existing
DreamWaQ defaults. The training entry point resolves the new fully-qualified
runner/algorithm names through the normal rsl_rl callable resolver.

## Checkpoint Contract

The new runner stores the standard actor/critic/optimizer/iteration fields plus
the AMP discriminator state, AMP normalizer state, AMP replay contents, AMP
manifest hash, AMP state dimension, and AMP update count. Loading an old
DreamWaQ checkpoint into this task fails clearly with a policy-shape mismatch;
loading a pure-MLP checkpoint restores the complete AMP state by default.

## Validation

Tests must cover:

- pure MLP policy construction has no CENet/VAE/history optimizer;
- actor consumes the existing flattened `policy` group and critic consumes the
  configured critic group;
- 31D AMP state and terminal correction remain unchanged;
- additive reward is exactly task plus AMP reward;
- discriminator and AMP normalizer update during one synthetic PPO update;
- discriminator gradients are excluded from PPO global clipping ownership;
- AMP checkpoint save/load restores discriminator and normalizer state;
- old DreamWaQ task registration remains present;
- new task registration resolves to the new environment and runner.

The first runtime validation is a headless reference-parity smoke run of 300 to
500 iterations on the flat task with the merged actual-state dataset. Only
after the smoke run produces checkpoints and TensorBoard scalars will the new
task be used for long mixed-terrain training.
