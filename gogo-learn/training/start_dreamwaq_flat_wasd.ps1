param(
    [Parameter(Mandatory = $true)][string]$Checkpoint,
    [string]$Task = 'Gogo-A1-PACE-DreamWaQ-AMP-Play-v0',
    [double]$MinX = -1.0,
    [double]$MaxX = 2.0,
    [double]$MaxY = 0.3,
    [double]$MaxYaw = 1.5,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$Selected = Get-Item -LiteralPath $Checkpoint
if ($Selected.PSIsContainer) {
    # Select within this run only, so another experiment cannot replace the model.
    $Models = @(Get-ChildItem -LiteralPath $Selected.FullName -File -Filter 'model_*.pt' |
        Where-Object { $_.BaseName -match '^model_\d+$' } |
        Sort-Object { [long]($_.BaseName.Substring(6)) } -Descending)
    if (-not $Models.Count) { throw "No saved model in run: $($Selected.FullName)" }
    $Selected = $Models[0]
}
foreach ($Value in @($MinX, $MaxX, $MaxY, $MaxYaw)) {
    if ([double]::IsNaN($Value) -or [double]::IsInfinity($Value)) { throw 'Command limits must be finite' }
}
if ($MinX -gt 0 -or $MaxX -lt 0 -or $MaxY -lt 0 -or $MaxYaw -lt 0) { throw 'Command limits must include zero' }
$PythonExe = 'D:\NVIDIA\env_isaaclab\Scripts\python.exe'
$Arguments = @('-u', (Join-Path $RepoRoot 'training\isaaclab_dreamwaq_teleop_follow.py'),
    '--task', $Task, '--checkpoint', $Selected.FullName,
    '--num_envs', '1', '--terrain-preset', 'flat',
    '--min-x', $MinX.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
    '--max-x', $MaxX.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
    '--max-y', $MaxY.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
    '--max-yaw', $MaxYaw.ToString('R', [Globalization.CultureInfo]::InvariantCulture))
if ($DryRun) {
    [ordered]@{ Python = $PythonExe; Checkpoint = $Selected.FullName; Arguments = $Arguments } | ConvertTo-Json
    return
}

$Dependencies = 'D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813'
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
$env:PYTHONPATH = "$Runtime;$env:A1_PACE_REPOSITORY_ROOT\source\pace_sim2real;$RepoRoot;$env:ISAACLAB_PATH\scripts\reinforcement_learning\rsl_rl"
Write-Host "DreamWaQ WASD: $($Selected.FullName)"
& $PythonExe @Arguments
if ($LASTEXITCODE -ne 0) { throw "DreamWaQ GUI exited with code $LASTEXITCODE" }
