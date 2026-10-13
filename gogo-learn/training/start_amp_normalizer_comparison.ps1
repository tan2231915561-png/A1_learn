param(
    [int]$Iterations = 500,
    [int]$NumEnvs = 1024,
    [string]$Checkpoint = '',
    [string]$RunName = 'from_model21599_amp_normalizer_v2_reset_mix01_amp09_500it_20261009'
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$Dependencies = 'D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813'
$PythonExe = 'D:\NVIDIA\env_isaaclab\Scripts\python.exe'
if (-not $Checkpoint) {
    $Checkpoint = Join-Path $RepoRoot 'logs\rsl_rl\gogo_a1_pace_dreamwaq_amp_continuation_v0\2026-10-09_07-05-14_from_model19600_amp09_task01_recovery_2000it_20261009\model_21599.pt'
}
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw "Checkpoint not found: $Checkpoint" }
if ($Iterations -le 0 -or $NumEnvs -le 0) { throw 'Iterations and NumEnvs must be positive' }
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

$env:GOGO_RESUME_PATH = [IO.Path]::GetFullPath($Checkpoint)
$env:GOGO_LOAD_OPTIMIZER = '1'
$env:GOGO_AMP_RESET_DISCRIMINATOR = '1'
$env:GOGO_AMP_NORMALIZER_RESET = '1'
$env:GOGO_AMP_OPTIMIZER_RESET = '1'
$env:GOGO_AMP_REPLAY_RESET = '1'
$env:GOGO_AMP_REWARD_MODE = 'lerp'
$env:GOGO_AMP_TASK_REWARD_LERP = '0.1'
$env:GOGO_AMP_REWARD_COEF = '2.0'
$env:GOGO_REWARD_PROFILE = 'flat_full_task_no_clearance'
$env:GOGO_AMP_MANIFEST = Join-Path $RepoRoot 'data\amp\a1_pace_mpc_actual_complete_ramps_20261008_015343\manifest.json'
$env:GOGO_AMP_FILTER_ABNORMAL_FRAMES = '1'
$env:GOGO_SAVE_INTERVAL = '100'
$env:GOGO_AMP_BATCH_SIZE = '24576'
$env:GOGO_AMP_REPLAY_BUFFER_SIZE = '1000000'
$env:GOGO_NUM_STEPS_PER_ENV = '24'
$env:GOGO_NUM_LEARNING_EPOCHS = '5'
$env:GOGO_NUM_MINI_BATCHES = '4'
$env:GOGO_AMP_FEATURE_ABLATION = 'full'
$env:GOGO_AMP_EXCLUDE_STAND = '0'

$LogDirectory = Join-Path $RepoRoot 'outputs\runtime'
New-Item -ItemType Directory -Force -Path $LogDirectory | Out-Null
$Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$Stdout = Join-Path $LogDirectory "amp_normalizer_v2_$Stamp.out.log"
$Stderr = Join-Path $LogDirectory "amp_normalizer_v2_$Stamp.err.log"
$Arguments = @('-u', (Join-Path $RepoRoot 'training\isaaclab_train.py'), '--task', 'Gogo-A1-PACE-DreamWaQ-AMP-Flat-v0', '--num_envs', $NumEnvs, '--headless', '--max_iterations', $Iterations, '--seed', '42', '--run_name', $RunName)
$Process = Start-Process -FilePath $PythonExe -ArgumentList $Arguments -WorkingDirectory $RepoRoot -WindowStyle Hidden -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -PassThru
[pscustomobject]@{ PID=$Process.Id; Checkpoint=$Checkpoint; RunName=$RunName; Iterations=$Iterations; Envs=$NumEnvs; Stdout=$Stdout; Stderr=$Stderr } | ConvertTo-Json
