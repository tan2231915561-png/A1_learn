param(
    [Parameter(Mandatory = $true)][string]$Checkpoint,
    [int]$Iterations = 20000,
    [int]$NumEnvs = 1024,
    [ValidateSet('On', 'Off')][string]$AmpMode = 'On',
    [Nullable[double]]$FlatTerrainRatio = $null,
    [string]$RunName = '',
    [ValidateSet('flat_go2_calibrated_no_clearance', 'flat_go2_calibrated', 'flat_stability', 'flat_stability_strong', 'flat_stability_stronger', 'flat_stability_tight_tracking', 'flat_stability_lateral_tracking', 'flat_stability_angular_lateral', 'flat_stability_lateral_stronger', 'flat_stability_yaw_hold', 'terrain_go2_adaptive_24000', 'terrain_stumble025_tracking120', 'terrain_go2_tracking_no_hip', 'terrain_go2_tracking_no_hip_lin120', 'terrain_go2_tracking_no_hip_lin144')]
    [string]$RewardProfile = 'flat_go2_calibrated_no_clearance',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
if (-not $RunName) {
    $ModelName = [IO.Path]::GetFileNameWithoutExtension($Checkpoint).Replace('model_', 'model')
    $MixName = $(if ($AmpMode -eq 'On') { 'task09_amp01' } else { 'task1_ampoff' })
    $RunName = "from_${ModelName}_terrain_no_rsi_${MixName}_continue${Iterations}it_$(Get-Date -Format yyyyMMdd)"
}
$Parameters = @{
    Task = 'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Curriculum-v0'
    Checkpoint = $Checkpoint
    Iterations = $Iterations
    NumEnvs = $NumEnvs
    AmpMode = $AmpMode
    RunName = $RunName
    RewardMode = 'lerp'
    TaskWeight = 0.9
    AmpRewardCoefficient = 0.5
    CommandRangeX = @(-0.6, 0.8)
    CommandRangeY = @(-0.3, 0.3)
    CommandRangeYaw = @(-1.1, 1.1)
    RewardProfile = $RewardProfile
    FlatTerrainRatio = $FlatTerrainRatio
    PreserveAMP = $true
    DryRun = $DryRun.IsPresent
}
& (Join-Path $PSScriptRoot 'start_amp_flat_calibrated_short_run.ps1') @Parameters
