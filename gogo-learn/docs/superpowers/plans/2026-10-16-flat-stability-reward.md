# 平地质心姿态稳定奖励 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a named flat-training reward profile that keeps commanded lateral motion while reducing lateral velocity residual, roll/pitch attitude error, and body angular motion, then run a 1000-iteration validation from migrated `model_20097`.

**Architecture:** Keep `flat_go2_calibrated` unchanged as the baseline. Define a derived profile in the centralized reward dictionary, expose it through the existing PowerShell launcher, and validate the exact weights with the existing reward-profile unit tests. Launch the experiment with reset optimizers and the existing deterministic 261D critic checkpoint.

**Tech Stack:** Python dictionaries and unittest; PowerShell launcher; IsaacLab/RSL-RL AMP training; TensorBoard event logs.

---

### Task 1: Lock the new reward profile with a failing test

**Files:**
- Modify: `tests/test_amp_reward_profiles.py`

- [ ] **Step 1: Add the expected profile test**

Add this method to `AmpRewardProfileTest`:

```python
    def test_flat_stability_profile_preserves_lateral_commands_and_strengthens_pose_terms(self) -> None:
        profile = get_reward_profile("flat_stability")

        self.assertEqual(profile["track_lin_vel_xy_exp"], {"weight": 1.0, "std": 0.25})
        self.assertEqual(profile["track_ang_vel_z_exp"], {"weight": 0.5, "std": 0.25})
        self.assertEqual(profile["base_height_l2"]["weight"], -5.0)
        self.assertEqual(profile["flat_orientation_l2"]["weight"], -0.8)
        self.assertEqual(profile["ang_vel_xy_l2"]["weight"], -0.10)
        self.assertEqual(profile["lateral_vel_penalty"]["weight"], -0.25)
        self.assertEqual(profile["dreamwaq_foot_clearance"]["weight"], -0.5)
```

- [ ] **Step 2: Run the focused test and verify it fails for the missing profile**

Run:

```powershell
D:\NVIDIA\env_isaaclab\Scripts\python.exe -m pytest tests/test_amp_reward_profiles.py -q
```

Expected: FAIL because `flat_stability` is not a registered profile.

### Task 2: Implement and expose the profile

**Files:**
- Modify: `gogo_learn/dreamwaq/amp_reward_config.py`
- Modify: `training/start_amp_flat_calibrated_short_run.ps1`

- [ ] **Step 1: Define the derived profile**

Add after `AMP_FLAT_GO2_CALIBRATED_REWARDS`:

```python
AMP_FLAT_STABILITY_REWARDS: dict[str, dict[str, Any]] = {
    **AMP_FLAT_GO2_CALIBRATED_REWARDS,
    "flat_orientation_l2": {"weight": -0.8},
    "ang_vel_xy_l2": {"weight": -0.10},
    "lateral_vel_penalty": {"weight": -0.25},
}
```

Register it in `REWARD_PROFILES` as `"flat_stability": AMP_FLAT_STABILITY_REWARDS`.

- [ ] **Step 2: Allow the profile through the launcher**

Change the launcher `RewardProfile` validation set to:

```powershell
[ValidateSet('flat_go2_calibrated_no_clearance', 'flat_go2_calibrated', 'flat_stability')]
```

- [ ] **Step 3: Run the focused tests and verify they pass**

Run:

```powershell
D:\NVIDIA\env_isaaclab\Scripts\python.exe -m pytest tests/test_amp_reward_profiles.py -q
```

Expected: all tests pass.

- [ ] **Step 4: Validate the exact training launcher configuration without starting it**

Run:

```powershell
& .\training\start_amp_flat_calibrated_short_run.ps1 -Task Gogo-A1-PACE-DreamWaQ-AMP-Flat-v0 -Iterations 1000 -NumEnvs 1024 -Checkpoint .\outputs\migrations\2026-10-16_from_model20097_critic261_deterministic_flat\model_20097.pt -RewardMode lerp -TaskWeight 0.9 -RewardProfile flat_stability -PreserveAMP -ResetOptimizers -RunName from_model20097_flat_stability_task09_amp01_1000it_20261016 -DryRun
```

Expected: JSON contains `RewardProfile: flat_stability`, `TaskWeight: 0.9`, `AmpWeight: 0.1`, and `PPOCENetOptimizer: reset`.

### Task 3: Commit and run the validation experiment

**Files:**
- Create: `outputs/2026-10-16/from_model20097_flat_stability_task09_amp01_1000it_20261016/handoff.json`
- Create: `outputs/2026-10-16/from_model20097_flat_stability_task09_amp01_1000it_20261016/infer_latest.ps1`

- [ ] **Step 1: Commit the configuration change**

Run:

```powershell
git add gogo_learn/dreamwaq/amp_reward_config.py training/start_amp_flat_calibrated_short_run.ps1 tests/test_amp_reward_profiles.py
git commit -m "feat: add flat stability reward profile"
```

- [ ] **Step 2: Start the 1000-iteration flat run from model_20097**

Run the validated launcher command from Task 2 without `-DryRun`. Keep the current baseline run untouched and use the deterministic migrated checkpoint.

- [ ] **Step 3: Start a dedicated TensorBoard instance for this run**

Use port `6023` and the new run directory as the logdir so the scalar page is immediately responsive. Record the URL in `handoff.json`.

- [ ] **Step 4: Create the latest-checkpoint inference wrapper**

The wrapper must resolve the newest `model_*.pt` under the run directory and call `training/start_dreamwaq_flat_wasd.ps1 -Task Gogo-A1-PACE-DreamWaQ-AMP-Privileged-Play-v0 -Checkpoint <run-directory>`.

- [ ] **Step 5: Verify startup metrics**

Confirm stdout and TensorBoard contain the new reward profile weights, no NaN, and these tags: `Episode_Reward/flat_orientation_l2`, `Episode_Reward/lateral_vel_penalty`, `Metrics/AMP/lateral_velocity_error_rms`, and `Metrics/base_velocity/error_vel_xy`.
