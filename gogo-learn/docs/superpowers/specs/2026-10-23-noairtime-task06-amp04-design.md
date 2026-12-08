# A1 no-airtime task0.6/AMP0.4 continuation

The user approved starting specifically from model_54991.pt, disabling feet_air_time and changing task/style mixing to0.6/0.4 for1500 additional updates. Expected labels54991..56490, final model_56490.pt. This supersedes the completed1000-update feet-airtime branch; do not resume55990.

Reuse the existing linked worktree and isolated output directory. Preserve4096 environments,200 columns,75% complex terrain, all6 complex families, stdX/Y0.20, linear tracking2.48832, angXY-0.25, yawstd0.5/weight0.5, actionrate-0.02, stumble-0.125, basecontact1s, AMP coefficient0.5/batch24576/replay1000000, expert manifest and all remaining source settings. Restore policy, critic, CENet, optimizer, discriminator, normalizer, terrain and command curricula. Replay refills through the existing restore path.

Use explicit disabled weight and null reward override; verify the saved environment equals source54991 except log location. Agent changes are only run_name and amp_task_reward_lerp. Verify source hash, finite state, exact-run process, advancing iterations/checkpoint and learner updates. Publish TensorBoard6063 and an exact-run inference command. A quiet completion monitor may verify final1500-update budget and pause itself; never retune/restart automatically.
