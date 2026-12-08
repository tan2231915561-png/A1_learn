param(
    [int]$Iterations = 500,
    [int]$NumEnvs = 1024,
    [string]$Checkpoint = '',
    [string]$RunName = '',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if (-not $Checkpoint) {
    $Checkpoint = Join-Path $RepoRoot 'logs\rsl_rl\gogo_a1_pace_dreamwaq_amp_continuation_v0\2026-10-10_12-38-50_from_model20097_cenet_past5_clean_accdt_terrain_task09_amp01_continue20000it_20261010\model_25900.pt'
}
if (-not $RunName) {
    $RunName = "from_model25900_terrain_recovery_task09_amp01_preserve_${Iterations}it_$(Get-Date -Format yyyyMMdd)"
}
$Parameters = @{
    Task = 'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Recovery-v0'
    Iterations = $Iterations
    NumEnvs = $NumEnvs
    Checkpoint = $Checkpoint
    RewardMode = 'lerp'
    TaskWeight = 0.9
    AmpRewardCoefficient = 0.5
    CommandRangeX = @(-0.6, 0.8)
    CommandRangeY = @(-0.3, 0.3)
    CommandRangeYaw = @(-1.1, 1.1)
    PreserveAMP = $true
    RunName = $RunName
    DryRun = $DryRun.IsPresent
}
& (Join-Path $PSScriptRoot 'start_amp_flat_calibrated_short_run.ps1') @Parameters
