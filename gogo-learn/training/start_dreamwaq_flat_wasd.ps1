[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Checkpoint,
    [string]$Task = 'Gogo-A1-PACE-DreamWaQ-AMP-Play-v0',
    [Alias('Mode')]
    [ValidateSet('keyboard', 'fixed')]
    [string]$ControlMode = 'keyboard',
    [Alias('Vx', 'Speed')][double]$InitialCommandX = 0.0,
    [Alias('Vy')][double]$InitialCommandY = 0.0,
    [Alias('Yaw')][double]$InitialCommandYaw = 0.0,
    [double]$MinX = -1.0,
    [double]$MaxX = 2.0,
    [double]$MaxY = 0.3,
    [double]$MaxYaw = 1.5,
    [ValidateSet('heading', 'direct')][string]$YawControl = 'heading',
    [double]$HeadingKp = 1.0,
    [double]$HeadingKd = 0.2,
    [Alias('Terrain')]
    [ValidateSet('mixed', 'flat', 'stairs', 'rough', 'boxes', 'low', 'mid', 'high')]
    [string]$TerrainPreset = 'flat',
    [Nullable[double]]$TerrainDifficultyMin = $null,
    [Nullable[double]]$TerrainDifficultyMax = $null,
    [ValidatePattern('^(cpu|cuda(:[0-9]+)?)$')]
    [string]$Device = 'cpu',
    [switch]$Headless,
    [ValidateRange(0, 100000)][int]$Steps = 0,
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
foreach ($Value in @($MinX, $MaxX, $MaxY, $MaxYaw, $InitialCommandX, $InitialCommandY, $InitialCommandYaw, $HeadingKp, $HeadingKd)) {
    if ([double]::IsNaN($Value) -or [double]::IsInfinity($Value)) { throw 'Commands and command limits must be finite' }
}
if ($MinX -gt 0 -or $MaxX -lt 0 -or $MaxY -lt 0 -or $MaxYaw -lt 0) { throw 'Command limits must include zero' }
if ($HeadingKp -lt 0 -or $HeadingKd -lt 0) { throw 'Heading gains must be nonnegative' }
if ($InitialCommandX -lt $MinX -or $InitialCommandX -gt $MaxX -or
    [Math]::Abs($InitialCommandY) -gt $MaxY -or [Math]::Abs($InitialCommandYaw) -gt $MaxYaw) {
    throw 'Requested command is outside speed limits; adjust MinX/MaxX/MaxY/MaxYaw or reduce Vx/Vy/Yaw'
}
$ControlMode = $ControlMode.ToLowerInvariant()
$TerrainPreset = $TerrainPreset.ToLowerInvariant()
$Device = $Device.ToLowerInvariant()
if (($null -eq $TerrainDifficultyMin) -ne ($null -eq $TerrainDifficultyMax)) {
    throw 'TerrainDifficultyMin and TerrainDifficultyMax must be supplied together'
}
if ($null -ne $TerrainDifficultyMin) {
    if ($TerrainPreset -eq 'flat') { throw 'Flat terrain has no difficulty range; choose another TerrainPreset' }
    foreach ($Value in @($TerrainDifficultyMin, $TerrainDifficultyMax)) {
        if ([double]::IsNaN($Value) -or [double]::IsInfinity($Value)) { throw 'Terrain difficulty must be finite' }
    }
    if ($TerrainDifficultyMin -lt 0 -or $TerrainDifficultyMax -gt 1 -or $TerrainDifficultyMin -gt $TerrainDifficultyMax) {
        throw 'Terrain difficulty must satisfy 0 <= min <= max <= 1'
    }
}
$PythonExe = if ($env:GOGO_ISAACLAB_PYTHON) {
    $env:GOGO_ISAACLAB_PYTHON
} elseif (Test-Path 'D:\NVIDIA\env_isaaclab\Scripts\python.exe') {
    'D:\NVIDIA\env_isaaclab\Scripts\python.exe'
} else { 'python' }
$Arguments = @('-u', (Join-Path $RepoRoot 'training\isaaclab_dreamwaq_teleop_follow.py'),
    '--task', $Task, '--checkpoint', $Selected.FullName,
    '--device', $Device,
    '--num_envs', '1', '--terrain-preset', $TerrainPreset,
    '--control-mode', $ControlMode,
    '--yaw-control', $YawControl.ToLowerInvariant(),
    '--heading-kp', $HeadingKp.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
    '--heading-kd', $HeadingKd.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
    '--initial-command-x', $InitialCommandX.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
    '--initial-command-y', $InitialCommandY.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
    '--initial-command-yaw', $InitialCommandYaw.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
    '--min-x', $MinX.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
    '--max-x', $MaxX.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
    '--max-y', $MaxY.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
    '--max-yaw', $MaxYaw.ToString('R', [Globalization.CultureInfo]::InvariantCulture))
if ($null -ne $TerrainDifficultyMin) {
    $Arguments += @('--terrain-difficulty-min', $TerrainDifficultyMin.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
                    '--terrain-difficulty-max', $TerrainDifficultyMax.ToString('R', [Globalization.CultureInfo]::InvariantCulture))
}
if ($Headless) { $Arguments += '--headless' }
if ($Steps) { $Arguments += @('--steps', "$Steps") }
if ($DryRun) {
    [ordered]@{ Python = $PythonExe; Checkpoint = $Selected.FullName; Arguments = $Arguments } | ConvertTo-Json
    return
}

if (!$env:ISAACLAB_PATH) { $env:ISAACLAB_PATH = 'D:\NVIDIA\IsaacLab' }
if (!(Test-Path -LiteralPath (Join-Path $env:ISAACLAB_PATH 'scripts/reinforcement_learning/rsl_rl/cli_args.py'))) {
    throw 'Set ISAACLAB_PATH to the Isaac Lab source directory.'
}
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$env:GOGO_A1_LATENCY_MODEL = '0'
$env:GOGO_SKIP_EXPORT = '1'
$env:GOGO_REQUIRE_DREAMWAQ_RSL = '1'
$BundledRsl = 'D:/NVIDIA/dependencies/a1_pace_dreamwaq_remote_20260813/runtime/rsl_rl_3_0_1'
if (!$env:GOGO_RSL_RL_RUNTIME -and (Test-Path -LiteralPath $BundledRsl)) {
    $env:GOGO_RSL_RL_RUNTIME = $BundledRsl
}
$PyPaths = @($env:GOGO_RSL_RL_RUNTIME, $RepoRoot, (Join-Path $env:ISAACLAB_PATH 'scripts/reinforcement_learning/rsl_rl'))
if (!$Task.StartsWith('Gogo2-')) {
    $Dependencies = 'D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813'
    if (!$env:A1_PACE_REPOSITORY_ROOT) { $env:A1_PACE_REPOSITORY_ROOT = Join-Path $Dependencies 'snapshot\pace-sim2real' }
    if (!$env:A1_PACE_FIT_MANIFEST) { $env:A1_PACE_FIT_MANIFEST = Join-Path $env:A1_PACE_REPOSITORY_ROOT 'logs\pace\a1\26_08_13_14-55-03\a1_pace_fit_manifest.posthoc.json' }
    if (!$env:PACE_MEAN) { $env:PACE_MEAN = Join-Path $env:A1_PACE_REPOSITORY_ROOT 'logs\pace\a1\26_08_13_14-55-03\mean_199.pt' }
    if (!$env:GOGO_RSL_RL_RUNTIME) { $env:GOGO_RSL_RL_RUNTIME = Join-Path $Dependencies 'runtime\rsl_rl_3_0_1' }
    $PyPaths = @($env:GOGO_RSL_RL_RUNTIME, (Join-Path $env:A1_PACE_REPOSITORY_ROOT 'source/pace_sim2real')) + $PyPaths
}
$env:PYTHONPATH = (($PyPaths + @($env:PYTHONPATH)) | Where-Object { $_ } | Select-Object -Unique) -join [IO.Path]::PathSeparator
Write-Host "DreamWaQ WASD: $($Selected.FullName)"
Write-Host "DreamWaQ compute device: $Device; rendering uses GPU"
Write-Host "DreamWaQ mode: $ControlMode; terrain: $TerrainPreset; command: $InitialCommandX, $InitialCommandY, $InitialCommandYaw"
Write-Host "DreamWaQ yaw control: $YawControl; heading P=$HeadingKp D=$HeadingKd; yaw limit=$MaxYaw rad/s"
& $PythonExe @Arguments
if ($LASTEXITCODE -ne 0) { throw "DreamWaQ GUI exited with code $LASTEXITCODE" }
