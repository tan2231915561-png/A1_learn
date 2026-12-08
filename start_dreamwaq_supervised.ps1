[CmdletBinding()]
param(
    [ValidateRange(7, 4096)][int]$NumEnvs = 256,
    [ValidateRange(1, 100000)][int]$SupervisedSteps = 600,
    [ValidateRange(1, 10000)][int]$SupervisedEpochs = 20,
    [ValidateRange(1, 100000)][int]$PpoIterations = 1000,
    [ValidatePattern('^(cpu|cuda:[0-9]+)$')][string]$Device = 'cuda:0',
    [int]$Seed = 42,
    [ValidateSet('Legacy','Phase','ZeroPhase')][string]$ActorPhase = 'Legacy',
    [string]$OutputDirectory
)
$ErrorActionPreference = 'Stop'
$project = Join-Path $PSScriptRoot 'gogo-learn'
$python = if ($env:GOGO_ISAACLAB_PYTHON) {
    $env:GOGO_ISAACLAB_PYTHON
} elseif (Test-Path 'D:/NVIDIA/env_isaaclab/Scripts/python.exe') {
    'D:/NVIDIA/env_isaaclab/Scripts/python.exe'
} else { 'python' }
$isaacLab = if ($env:ISAACLAB_PATH) { $env:ISAACLAB_PATH } else { 'D:/NVIDIA/IsaacLab' }
if (!(Test-Path -LiteralPath (Join-Path $isaacLab 'scripts/reinforcement_learning/rsl_rl/train.py'))) {
    throw 'Set ISAACLAB_PATH to the Isaac Lab source directory.'
}
$BundledRsl = 'D:/NVIDIA/dependencies/a1_pace_dreamwaq_remote_20260813/runtime/rsl_rl_3_0_1'
if (!$env:GOGO_RSL_RL_RUNTIME -and (Test-Path -LiteralPath $BundledRsl)) {
    $env:GOGO_RSL_RL_RUNTIME = $BundledRsl
}
$rsl = $env:GOGO_RSL_RL_RUNTIME
$pyPaths = @($rsl, $project, (Join-Path $isaacLab 'scripts/reinforcement_learning/rsl_rl'), $env:PYTHONPATH)
if (!$OutputDirectory) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $OutputDirectory = Join-Path $project "outputs/gogo2_dreamwaq_supervised_$stamp"
}
$runRoot = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
$launchEnv = @{
    ISAACLAB_PATH = $isaacLab
    OMNI_KIT_ACCEPT_EULA = 'YES'
    GOGO_RSL_RL_RUNTIME = $rsl
    GOGO_REQUIRE_DREAMWAQ_RSL = '1'
    GOGO2_MOTOR_MODEL = 'bam_m2'
    GOGO2_REWARD_PROFILE = 'robot'
    GOGO2_SUPERVISED_REFERENCE = (Join-Path $project 'assets/gogo2/supervised_reference.npz')
    GOGO2_SUPERVISED_STEPS = "$SupervisedSteps"
    GOGO2_SUPERVISED_EPOCHS = "$SupervisedEpochs"
    PYTHONPATH = ($pyPaths | Where-Object { $_ } | Select-Object -Unique) -join [IO.Path]::PathSeparator
}
$previous = @{}
$overrides = @((Get-ChildItem Env:GOGO_*).Name) + @($launchEnv.Keys) | Select-Object -Unique
foreach ($name in $overrides) {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    [Environment]::SetEnvironmentVariable($name, $launchEnv[$name], 'Process')
}
$task = switch ($ActorPhase) {
    'Phase' { 'Gogo2-DreamWaQ-Supervised-Phase-Flat-v0' }
    'ZeroPhase' { 'Gogo2-DreamWaQ-Supervised-ZeroPhase-Flat-v0' }
    default { 'Gogo2-DreamWaQ-Supervised-Flat-v0' }
}
$trainingArgs = @(
    '-u', (Join-Path $project 'training/isaaclab_train.py'),
    '--task', $task, '--num_envs', "$NumEnvs",
    '--max_iterations', "$PpoIterations", '--device', $Device, '--seed', "$Seed", '--headless'
)
Push-Location -LiteralPath $runRoot
try {
    & $python @trainingArgs
    if ($LASTEXITCODE) { throw "GoGoBot training exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
    foreach ($name in $overrides) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
}
