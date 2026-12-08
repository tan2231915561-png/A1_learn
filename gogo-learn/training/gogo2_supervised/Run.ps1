[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('train','startup_probe','evaluate','mixed_command_probe')][string]$Stage,
    [Parameter(Mandatory)][string]$RunDirectory,
    [Parameter(Mandatory)][string]$Origin,
    [switch]$Jump,
    [switch]$Unequal,
    [int[]]$Epochs,
    [ValidateRange(1, 10000)][int]$TrainEpochs = 40
)
$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$originPath = (Resolve-Path -LiteralPath $Origin).Path
if ($Stage -eq 'train') {
    if (Test-Path -LiteralPath $RunDirectory) { throw "Choose a new training directory: $RunDirectory" }
    $output = (New-Item -ItemType Directory -Path $RunDirectory).FullName
} else {
    $output = (Resolve-Path -LiteralPath $RunDirectory).Path
}
if (!$env:ISAACLAB_PATH) { $env:ISAACLAB_PATH = 'D:/NVIDIA/IsaacLab' }
if (!(Test-Path -LiteralPath (Join-Path $env:ISAACLAB_PATH 'scripts/reinforcement_learning/rsl_rl/cli_args.py'))) {
    throw 'Set ISAACLAB_PATH to the Isaac Lab source directory.'
}
$python = if ($env:GOGO_ISAACLAB_PYTHON) {
    $env:GOGO_ISAACLAB_PYTHON
} elseif (Test-Path 'D:/NVIDIA/env_isaaclab/Scripts/python.exe') {
    'D:/NVIDIA/env_isaaclab/Scripts/python.exe'
} else { 'python' }
$BundledRsl = 'D:/NVIDIA/dependencies/a1_pace_dreamwaq_remote_20260813/runtime/rsl_rl_3_0_1'
if (!$env:GOGO_RSL_RL_RUNTIME -and (Test-Path -LiteralPath $BundledRsl)) {
    $env:GOGO_RSL_RL_RUNTIME = $BundledRsl
}
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$env:GOGO_REQUIRE_DREAMWAQ_RSL = '1'
$env:GOGO2_MOTOR_MODEL = 'bam_m2'
$env:GOGO2_REWARD_PROFILE = 'robot'
$pyPaths = @($env:GOGO_RSL_RL_RUNTIME, $project, (Join-Path $env:ISAACLAB_PATH 'scripts/reinforcement_learning/rsl_rl'), $env:PYTHONPATH)
$env:PYTHONPATH = ($pyPaths | Where-Object { $_ } | Select-Object -Unique) -join [IO.Path]::PathSeparator
$reference = Join-Path $project 'assets/gogo2/supervised_reference.npz'
$extraArgs = @()
if ($Stage -eq 'train') { $extraArgs += @('--train-epochs', "$TrainEpochs") }
if ($Stage -eq 'evaluate' -and $Jump) { $extraArgs += '--jump' }
if ($Stage -eq 'mixed_command_probe' -and $Unequal) { $extraArgs += '--unequal' }
if ($Stage -ne 'train' -and $Epochs) { $extraArgs += @('--epochs') + @($Epochs | ForEach-Object { "$_" }) }
Push-Location -LiteralPath $project
try {
    & $python -u (Join-Path $PSScriptRoot "$Stage.py") --reference $reference --headless --device cuda:0 --output $output --origin $originPath @extraArgs
    if ($LASTEXITCODE -ne 0) { throw "$Stage exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
