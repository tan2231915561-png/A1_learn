param(
    [ValidateSet('Gogo-A1-PACE-DreamWaQ-AMP-Flat-v0', 'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Curriculum-v0', 'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Recovery-v0', 'Gogo-A1-PACE-DreamWaQ-AMP-Go2-Zero-Offset-v0', 'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-v0', 'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-Sampled-v0')]
    [string]$Task = 'Gogo-A1-PACE-DreamWaQ-AMP-Flat-v0',
    [int]$Iterations = 500,
    [int]$NumEnvs = 1024,
    [string]$Checkpoint = '',
    [ValidateSet('On', 'Off')][string]$AmpMode = 'On',
    [ValidateSet('additive', 'lerp')][string]$RewardMode = 'additive',
    [double]$TaskWeight = 0.9,
    [Nullable[double]]$AmpRewardCoefficient = $null,
    [double[]]$CommandRangeX = @(),
    [double[]]$CommandRangeY = @(),
    [double[]]$CommandRangeYaw = @(),
    [Nullable[double]]$FlatTerrainRatio = $null,
    [switch]$PreserveAMP,
    [switch]$ResetOptimizers,
    [ValidateSet('flat_go2_calibrated_no_clearance', 'flat_go2_calibrated', 'flat_stability', 'flat_stability_strong', 'flat_stability_stronger', 'flat_stability_tight_tracking', 'flat_stability_lateral_tracking', 'flat_stability_angular_lateral', 'flat_stability_lateral_stronger', 'flat_stability_yaw_hold', 'terrain_go2_adaptive_24000', 'terrain_stumble025_tracking120', 'terrain_go2_tracking_no_hip', 'terrain_go2_tracking_no_hip_lin120', 'terrain_go2_tracking_no_hip_lin144')]
    [string]$RewardProfile = 'flat_go2_calibrated_no_clearance',
    [string]$RunName = '',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$Dependencies = 'D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813'
$PythonExe = 'D:\NVIDIA\env_isaaclab\Scripts\python.exe'
$AmpEnabled = $AmpMode -eq 'On'
if (-not $Checkpoint) {
    $Checkpoint = Join-Path $RepoRoot 'logs\rsl_rl\gogo_a1_pace_dreamwaq_amp_continuation_v0\2026-10-08_22-29-57_from_model17599_amp09_task01_continue_2000it_20261008\model_19598.pt'
}
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw "Checkpoint not found: $Checkpoint" }
if ($Iterations -le 0 -or $NumEnvs -le 0) { throw 'Iterations and NumEnvs must be positive' }
if ([double]::IsNaN($TaskWeight) -or [double]::IsInfinity($TaskWeight) -or $TaskWeight -le 0) {
    throw 'TaskWeight must be finite and greater than zero'
}
if ($AmpEnabled -and $RewardMode -eq 'lerp' -and $TaskWeight -ge 1) {
    throw 'TaskWeight must be strictly below one in lerp mode'
}
if ($RewardMode -eq 'additive' -and $TaskWeight -gt 1) {
    throw 'TaskWeight must be no greater than one in additive mode'
}
if ($null -ne $FlatTerrainRatio) {
    if ([double]::IsNaN($FlatTerrainRatio) -or [double]::IsInfinity($FlatTerrainRatio) -or $FlatTerrainRatio -lt 0 -or $FlatTerrainRatio -gt 1) {
        throw 'FlatTerrainRatio must be finite and between zero and one'
    }
}
$AmpBatch = [int]($NumEnvs * 24 / 4)
$ReplayCapacity = [Math]::Max($AmpBatch, [int][Math]::Floor(1000000 * $NumEnvs / 4096))
$AmpCoefficient = 0.5
if ($null -ne $AmpRewardCoefficient) {
    $AmpCoefficient = [double]$AmpRewardCoefficient
    if ([double]::IsNaN($AmpCoefficient) -or [double]::IsInfinity($AmpCoefficient) -or $AmpCoefficient -lt 0) {
        throw 'AmpRewardCoefficient must be finite and non-negative'
    }
} elseif ($AmpEnabled -and $RewardMode -eq 'lerp') {
    # Preserve the reference AMP/task ratio: reward = TaskWeight * (task + 0.01*f(D)).
    $AmpCoefficient = 0.5 * $TaskWeight / (1.0 - $TaskWeight)
}
if (-not $RunName) {
    $ModelName = [IO.Path]::GetFileNameWithoutExtension($Checkpoint).Replace('model_', 'model')
    $RunName = "from_${ModelName}_flat_calibrated_${RewardMode}_rsi85_push_${Iterations}it_$(Get-Date -Format yyyyMMdd)"
}
$RangeBindings = @(
    @{ Name = 'x'; EnvName = 'GOGO_COMMAND_RANGE_X'; Value = $CommandRangeX },
    @{ Name = 'y'; EnvName = 'GOGO_COMMAND_RANGE_Y'; Value = $CommandRangeY },
    @{ Name = 'yaw'; EnvName = 'GOGO_COMMAND_RANGE_YAW'; Value = $CommandRangeYaw }
)
$CommandRanges = [ordered]@{}
foreach ($Binding in $RangeBindings) {
    if (-not $Binding.Value.Count) { continue }
    if ($Binding.Value.Count -ne 2) { throw "CommandRange $($Binding.Name) must contain two values" }
    foreach ($Value in $Binding.Value) {
        if ([double]::IsNaN($Value) -or [double]::IsInfinity($Value)) { throw 'Command ranges must be finite' }
    }
    if ($Binding.Value[0] -gt 0 -or $Binding.Value[1] -lt 0) { throw 'Command ranges must satisfy min <= 0 <= max' }
    $CommandRanges[$Binding.Name] = $Binding.Value
}
$Settings = [ordered]@{
    Task = $Task
    Checkpoint = [IO.Path]::GetFullPath($Checkpoint)
    RunName = $RunName
    Iterations = $Iterations
    Envs = $NumEnvs
    AmpMode = $AmpMode
    AmpEnabled = $AmpEnabled
    AmpTrainingEnabled = $AmpEnabled
    RewardMode = $RewardMode
    TaskWeight = $(if ($AmpEnabled -and $RewardMode -eq 'lerp') { $TaskWeight } else { 1.0 })
    AmpWeight = $(if (-not $AmpEnabled) { 0.0 } elseif ($RewardMode -eq 'lerp') { 1.0 - $TaskWeight } else { 1.0 })
    AmpRewardCoefficient = $(if ($AmpEnabled) { $AmpCoefficient } else { 0.0 })
    AmpBatch = $(if ($AmpEnabled) { $AmpBatch } else { 0 })
    ReplayCapacity = $(if ($AmpEnabled) { $ReplayCapacity } else { 0 })
    RewardProfile = $RewardProfile
    FlatTerrainRatio = $FlatTerrainRatio
    PPOCENetOptimizer = $(if ($ResetOptimizers) { 'reset' } else { 'preserve' })
    LoadOptimizer = -not $ResetOptimizers.IsPresent
    AMPState = $(if (-not $AmpEnabled) { 'frozen; replay disabled' } elseif ($PreserveAMP) { 'restore; replay refills' } else { 'rebuild' })
    CommandRanges = $CommandRanges
}
if ($DryRun) { $Settings | ConvertTo-Json; return }
$ActiveTraining = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'isaaclab_train\.py'
})
if ($ActiveTraining.Count) { throw 'An IsaacLab training process is already running' }

$env:ISAACLAB_PATH = 'D:\NVIDIA\IsaacLab'
$env:A1_PACE_REPOSITORY_ROOT = Join-Path $Dependencies 'snapshot\pace-sim2real'
$env:A1_PACE_FIT_MANIFEST = Join-Path $env:A1_PACE_REPOSITORY_ROOT 'logs\pace\a1\26_08_13_14-55-03\a1_pace_fit_manifest.posthoc.json'
$env:PACE_MEAN = Join-Path $env:A1_PACE_REPOSITORY_ROOT 'logs\pace\a1\26_08_13_14-55-03\mean_199.pt'
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$env:GOGO_A1_LATENCY_MODEL = '0'
$env:GOGO_SKIP_EXPORT = '1'
$env:GOGO_REQUIRE_DREAMWAQ_RSL = '1'
$Runtime = Join-Path $Dependencies 'runtime\rsl_rl_3_0_1'
$env:GOGO_RSL_RL_RUNTIME = $Runtime
$PaceSource = Join-Path $env:A1_PACE_REPOSITORY_ROOT 'source\pace_sim2real'
$env:PYTHONPATH = "$Runtime;$PaceSource;$RepoRoot;$env:ISAACLAB_PATH\scripts\reinforcement_learning\rsl_rl"

$env:GOGO_RESUME_PATH = $Settings.Checkpoint
$env:GOGO_LOAD_OPTIMIZER = $(if ($Settings.LoadOptimizer) { '1' } else { '0' })
$env:GOGO_AMP_ENABLED = $(if ($AmpEnabled) { '1' } else { '0' })
$AmpResetFlag = $(if (-not $AmpEnabled -or $PreserveAMP) { '0' } else { '1' })
$env:GOGO_AMP_RESET_DISCRIMINATOR = $AmpResetFlag
$env:GOGO_AMP_NORMALIZER_RESET = $AmpResetFlag
$env:GOGO_AMP_OPTIMIZER_RESET = $AmpResetFlag
$env:GOGO_AMP_REPLAY_RESET = $AmpResetFlag
foreach ($Binding in $RangeBindings) {
    if ($Binding.Value.Count) {
        $RangeText = ($Binding.Value | ForEach-Object { $_.ToString('R', [Globalization.CultureInfo]::InvariantCulture) }) -join ','
        Set-Item -LiteralPath "Env:$($Binding.EnvName)" -Value $RangeText
    } else {
        Remove-Item -LiteralPath "Env:$($Binding.EnvName)" -ErrorAction SilentlyContinue
    }
}
$env:GOGO_AMP_REWARD_MODE = $RewardMode
$env:GOGO_AMP_TASK_REWARD_LERP = $(if ($AmpEnabled) { $TaskWeight.ToString('R', [Globalization.CultureInfo]::InvariantCulture) } else { '1' })
$env:GOGO_AMP_REWARD_COEF = $AmpCoefficient.ToString('R', [Globalization.CultureInfo]::InvariantCulture)
$env:GOGO_REWARD_PROFILE = $Settings.RewardProfile
$env:GOGO_AMP_MANIFEST = Join-Path $RepoRoot 'data\amp\a1_pace_mpc_actual_complete_ramps_20261008_015343\manifest.json'
$env:GOGO_AMP_FILTER_ABNORMAL_FRAMES = '1'
$env:GOGO_SAVE_INTERVAL = '100'
$env:GOGO_AMP_BATCH_SIZE = [string]$AmpBatch
$env:GOGO_AMP_REPLAY_BUFFER_SIZE = [string]$ReplayCapacity
$env:GOGO_NUM_STEPS_PER_ENV = '24'
$env:GOGO_NUM_LEARNING_EPOCHS = '5'
$env:GOGO_NUM_MINI_BATCHES = '4'
$env:GOGO_AMP_FEATURE_ABLATION = 'full'
$env:GOGO_AMP_EXCLUDE_STAND = '0'
Remove-Item Env:GOGO_FIXED_COMMAND, Env:GOGO_TERRAIN_DIFFICULTY_MIN, Env:GOGO_TERRAIN_DIFFICULTY_MAX -ErrorAction SilentlyContinue
if ($null -ne $FlatTerrainRatio) {
    $env:GOGO_TERRAIN_FLAT_RATIO = $FlatTerrainRatio.ToString('R', [Globalization.CultureInfo]::InvariantCulture)
} else {
    Remove-Item Env:GOGO_TERRAIN_FLAT_RATIO -ErrorAction SilentlyContinue
}

$LogDirectory = Join-Path $RepoRoot 'outputs\runtime'
New-Item -ItemType Directory -Force -Path $LogDirectory | Out-Null
$Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$Stdout = Join-Path $LogDirectory "amp_flat_calibrated_$Stamp.out.log"
$Stderr = Join-Path $LogDirectory "amp_flat_calibrated_$Stamp.err.log"
$Arguments = @('-u', (Join-Path $RepoRoot 'training\isaaclab_train.py'), '--task', $Task, '--num_envs', $NumEnvs, '--headless', '--max_iterations', $Iterations, '--seed', '42', '--run_name', $RunName)
$Process = Start-Process -FilePath $PythonExe -ArgumentList $Arguments -WorkingDirectory $RepoRoot -WindowStyle Hidden -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -PassThru
$Settings.PID = $Process.Id
$Settings.Stdout = $Stdout
$Settings.Stderr = $Stderr
$Settings | ConvertTo-Json
