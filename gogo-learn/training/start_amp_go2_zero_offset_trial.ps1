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
    $Checkpoint = Join-Path $RepoRoot 'logs\rsl_rl\gogo_a1_pace_dreamwaq_amp_continuation_v0\2026-10-11_01-34-32_from_model28398_cleancritic_sharedheight_terrain_task09_amp01_preserve20000it_20261011\model_44000.pt'
}
if (-not $RunName) {
    $ModelName = [IO.Path]::GetFileNameWithoutExtension($Checkpoint).Replace('model_', 'model')
    $RunName = "from_${ModelName}_go2_zerooffset_clearance_terrain_task09_amp01_preserve${Iterations}it_$(Get-Date -Format yyyyMMdd)"
}
$Parameters = @{
    Task = 'Gogo-A1-PACE-DreamWaQ-AMP-Go2-Zero-Offset-v0'
    Iterations = $Iterations
    NumEnvs = $NumEnvs
    Checkpoint = $Checkpoint
    RewardMode = 'lerp'
    TaskWeight = 0.9
    AmpRewardCoefficient = 0.5
    RewardProfile = 'flat_go2_calibrated'
    CommandRangeX = @(-0.6, 0.8)
    CommandRangeY = @(-0.3, 0.3)
    CommandRangeYaw = @(-1.1, 1.1)
    PreserveAMP = $true
    RunName = $RunName
    DryRun = $DryRun.IsPresent
}
& (Join-Path $PSScriptRoot 'start_amp_flat_calibrated_short_run.ps1') @Parameters
