# Flat Tight Tracking 500 Iteration Trial

> Execute in the current session; the user approved the two reward changes and 500 iterations in chat.

**Goal:** Reduce uncommanded lateral motion while retaining commanded lateral locomotion.

**Architecture:** Add a named reward profile derived from `flat_stability_stronger`. Override only XY tracking std to 0.20 and lateral velocity residual weight to -1.5. Continue the completed yaw-hold trial from model_20596 with PPO/CENet optimizer and AMP state restored.

**Tech Stack:** Python, PowerShell, IsaacLab, DreamWaQ/PPO/AMP, TensorBoard.

## Steps

- [x] Add `flat_stability_tight_tracking` to `gogo_learn/dreamwaq/amp_reward_config.py` and the short-run launcher's ValidateSet. Angular tracking std remains 0.25; lateral error remains actual minus commanded body-frame velocity.
- [x] Run existing `tests/test_amp_reward_profiles.py` and `tests/test_amp_flat_training_launcher.py`. Dry-run the launcher and check the resolved profile, checkpoint, 500 iterations, 1024 environments, task 0.9 and AMP 0.1. Result: 15 passed.
- [x] Launch flat training with `-PreserveAMP`, without `-ResetOptimizers`. Save launch JSON and a handoff file under `outputs/2026-10-17/from_model20596_flat_tight_tracking_task09_amp01_continue500it_20261017/`.
- [x] Start TensorBoard on port 6027 with the exact new run directory, verify event data and open its URL. Save `infer_latest.ps1` with MinX/MaxX/MaxY/MaxYaw parameters forwarding to `training/start_dreamwaq_flat_wasd.ps1`. Verified 79 scalar tags and the new run's lateral penalty samples. Browser open request queued by Codex.
- [x] Verify effective env.yaml has XY std 0.20 and lateral weight -1.5; monitor to completion and record the final checkpoint, metrics and training duration. Dry-run the inference script against the final checkpoint. Completed at 13:33 on 2026-10-17; final checkpoint model_21095.pt; training time 2695.12 seconds. The background finalizer recorded completion and saved inference_dry_run.json.

## Result

Comparing each run's last 100 logged iterations (20497-20596 baseline, 20996-21095 trial): XY tracking error 0.191710 to 0.181298; yaw tracking error 0.219117 to 0.193947. Lateral penalty means are -0.002164 at weight -0.75 and -0.004494 at weight -1.5, giving approximate residual RMS 0.053715 to 0.054736 m/s. Thus tracking improved in these training summaries, while lateral residual did not clearly improve. These are episode-normalized training summaries over varying commands, not a controlled zero-command or straight-line evaluation.

## Interpretation

This trial uses a sharper tracking kernel, so raw tracking reward cannot be directly compared with the preceding run. Compare lateral residual magnitude (using the changed weight when interpreting its logged reward), tracking errors and termination rate. General training averages do not establish stationary drift or heading accuracy.
