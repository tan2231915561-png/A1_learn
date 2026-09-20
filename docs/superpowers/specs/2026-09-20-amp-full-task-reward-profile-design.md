# AMP Full-Task Reward Profile Design

## Goal

Add a one-switch reward profile for A1 DreamWaQ + AMP continuation training. The existing healthy flat AMP profile remains available, while a second profile enables every reward term that is instantiated by the continuation flat environment and has a valid implementation.

Training from `model_12746.pt` will retain the healthy run's reward mix:

- task reward: `0.65`
- AMP reward: `0.35`
- AMP reward coefficient: `2.0`
- AMP expert-state initialization: enabled

## Reward Profiles

`flat_style` preserves the current healthy baseline: only linear and angular velocity tracking are non-zero.

`flat_full_task` keeps those velocity weights and enables the existing continuation-flat terms:

| Term | Weight |
| --- | ---: |
| `track_lin_vel_xy_exp` | `50.0` |
| `track_ang_vel_z_exp` | `16.67` |
| `lin_vel_z_l2` | `-2.0` |
| `ang_vel_xy_l2` | `-0.05` |
| `flat_orientation_l2` | `-0.2` |
| `action_rate_l2` | `-0.01` |
| `dof_acc_l2` | `-2.5e-7` |
| `dof_pos_limits` | `-2.0` |
| `base_height_l2` | `-1.0` |
| `joint_power` | `-2.0e-5` |
| `action_smoothness` | `-0.01` |
| `power_distribution` | `-1.0e-5` |
| `dreamwaq_foot_clearance` | `-0.01` |

Terms that are `None` in the selected environment, such as the removed hip-deviation terms, remain disabled. A profile must never manufacture a reward term with missing function or parameters merely to claim that it is enabled.

## Configuration Interface

The centralized reward module remains the single source of weights. A profile resolver selects the profile from `GOGO_REWARD_PROFILE`; the default is `flat_style` for backward compatibility. Invalid profile names fail fast with the list of valid profiles.

The AMP environment calls the resolver at the end of `__post_init__`, after parent configuration has completed, so profile weights cannot be overwritten by inheritance.

## Training and Verification

The continuation run starts from the absolute `model_12746.pt` checkpoint with optimizer state restored and runs a two-iteration smoke test before the requested 1000 iterations.

The smoke test must show all instantiated `flat_full_task` terms in the Reward Manager and record their weights in `params/env.yaml`. The long run must keep finite AMP discriminator loss, AMP reward, discriminator accuracies, and policy noise, with no NaN/Inf. The run name identifies the profile and `mix065_amp035`.

