# A1 airtime repair implementation plan

> **For agentic workers:** Use executing-plans inline; request an independent reviewer before training launch.

**Goal:** Resume60499 for500updates with hip penalties disabled,30%flat terrain and nonnegative omnidirectional touchdown rewards.

**Architecture:** A torch-only reward adapter provides the repaired landing reward. Existing optional reward wiring selects it by explicit mode. Hip disabling is opt-in in the latest terrain task, with diagnostic snapshots captured independently by the retained height-floor term. Launcher switches preserve legacy defaults and record exact new settings.

**Tech Stack:** Python/PyTorch, IsaacLab, RSL-RL3.0.1, PowerShell.

- [x] Add behavioral tests in tests/test_omnidirectional_airtime.py for default-config repair mode, yaw/XY/deadband/zero commands, selected feet, short/expert/long flight rewards, contact-timer tolerance, invalid finite/range parameters and failure-before-config-mutation. Extend tests/test_terrain_posture.py for diagnostics without hip reward; use a lightweight adapter-loading config test for no-hip wiring. Run the new tests and observe intended failures before implementation.
- [x] Implement gogo_learn/dreamwaq/airtime.py and opt-in mode selection in isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py. Extract posture snapshot capture in gogo_learn/dreamwaq/terrain_posture.py; invoke from retained low_height_penalty via configured hip asset. Add disable_hip_penalties in terrain_posture_cfg.py and opt-in application in variable_tread_env_cfg.py. Run new and existing airtime/posture regressions with D:/NVIDIA/env_isaaclab/Scripts/python.exe -m pytest tests/test_omnidirectional_airtime.py tests/test_optional_feet_air_time.py tests/test_terrain_posture.py -q.
- [x] Extend training/start_speed_posture_continuation.ps1 with RepairAirtime, DisableHipPenalty and FlatRatio parameters. Repair mode sets threshold0.20,maxair0.35,linear deadband0.05,yaw deadband0.10; launcher passes flat0.30 and keeps existing run contracts. Dry-run60499/500updates/4096envs; inspect all environment settings. Request independent code review and fix findings, then commit only this task's files.
- [x] Launch once from60499 after confirming no other trainer. Inspect actual params/env.yaml and agent.yaml for30%flat and absence of all explicit hip posture rewards, repaired reward callable/parameters and identical observation/action/motor/AMP contracts. Validate finite checkpoint updates and optimizer progress after20updates. Create filtered TensorBoard on a free port, verify event data and open exact URL. Save launch/startup evidence plus a user-workspace run-specific inference helper accepting speed limits; report training status and executable command.


## Launch verification

Launched 2026-10-24 13:44:32 +08:00, wrapper PID 113396, run `2026-10-24_13-44-32_from_model60499_nohip_flat30_airtimefix_500it_20261024`. Source model60499 SHA256: `ec2dc6e10c534b39c182c9f04467e676f0bc55dad0d0642394153cabdbd8c2e2`. Backup `outputs/backups/nohip_airtime_20261024` includes code archive6429155, source checkpoint/configs and a verified hash manifest. Implementation commit2afa53d; design commit0a3b2d9. No other trainer was running; the user explicitly authorized500 updates from60499.

Verification at13:47:27 on model60520 passed:184 finite tensors; actor/critic/CENet/AMP changed36/12/24/6 tensors; PPO and CENet Adam steps754680->755120. Actual configuration differences are restricted to repaired airtime, hip reward removal, the diagnostic hip asset and terrain proportions. No active hip reward;60/200 flat columns and1229/4096 flat environments. Non-flat relative weights and geometry parameters are preserved. Numeric terrain columns restored successfully; family boundaries intentionally changed with30% flat. Observation/action/motor/event/command/AMP contracts are preserved. Startup offset range is approximately[-.034998,.034997].

85 focused regression tests plus30 subtests passed, and27 actual IsaacLab configuration/variable-tread tests passed. New behavioral tests reproduced missing-feature/configuration failures before implementation. Independent review found no launch blocker; its terrain restoration caveat is recorded in the spec and user handoff.

TensorBoard6070 HTTP confirms225 finite scalar tags, effective nonnegative airtime reward and no hip reward tags. The exact filtered URL was queued in Codex. User helper `outputs/a1_training_nohip_airtime_20261024/infer_latest.ps1` in `D:/A1_DreamWaq/My_unitree_go2_gym` resolves only this run and accepts terrain/speed limits; mixed-terrain dry-run selected60520. Startup verification and launch metadata are copied alongside the helper. No GUI inference or scheduled monitor was launched. Training continues toward60998; startup checks do not establish improved foot clearance or recovery.
