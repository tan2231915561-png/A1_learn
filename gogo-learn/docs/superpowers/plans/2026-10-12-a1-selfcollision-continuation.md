# A1 Self-Collision Continuation

Enable physical self-collisions in the existing GO2 zero-offset trial task and
its inherited play task. Retain the original DreamWaQ and terrain-recovery task
configuration. No network, reward, actuator, or optimizer changes are required.

The user authorized continuation from the latest checkpoint for 5000 iterations.
The source is model_44499.pt from the completed 2026-10-11_22-22-03 trial.

1. [x] Extend configuration tests to require self-collisions for train and play and
   preserve the baseline task setting. Verify failure before changing the flag.
2. [x] Enable the articulation self-collision flag and run the focused tests.
3. [x] Verify the spawned PhysX articulation flag and finite simulation steps, and
   check that the source model and training states load without resets.
4. [x] Launch 1024 environments for 5000 additional iterations with task/AMP 0.9/0.1,
   terrain curriculum, and checkpoint interval 100. Retain PPO/CENet/AMP optimizer
   and normalizer states. Replay transitions refill because checkpoints do not
   serialize the replay contents.
5. [x] Confirm progress and TensorBoard scalar writes, open the filtered run URL,
   and provide an executable single-dog WASD inference command.

Validation: nine existing/focused tests passed; a 64-environment simulation
confirmed the spawned /World/envs/env_0/Robot/trunk self-collision flag, 13 enabled
collision shapes, 120 finite rollout steps, and exact checkpoint/optimizer state
restoration. Read-only code review found no blocking issues.

Launched run:
2026-10-12_01-49-54_from_model44499_selfcollision_go2_zerooffset_clearance_terrain_task09_amp01_preserve5000it_20261012

Training PIDs at startup: 56620 (launcher), 43660 (runtime).
Actual 1024-environment terrain restoration: exact, mean level 5.1982.
TensorBoard: http://127.0.0.1:6012/ ; 224 scalar tags, latest verified step 44559.
Initial performance: approximately 2.7 seconds per iteration, ETA about 3.6 hours.
Inference helper: outputs/2026-10-12/selfcollision_continuation/infer_latest.ps1.
