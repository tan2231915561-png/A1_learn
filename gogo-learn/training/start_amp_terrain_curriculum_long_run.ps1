param(
    [Parameter(Mandatory = $true)][string]$Checkpoint,
    [int]$Iterations = 20000,
    [int]$NumEnvs = 1024,
    [string]$RunName = '',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
if (-not $RunName) {
    $ModelName = [IO.Path]::GetFileNameWithoutExtension($Checkpoint).Replace('model_', 'model')
    $RunName = "from_${ModelName}_terrain_rsi_flat85_task09_amp01_continue${Iterations}it_$(Get-Date -Format yyyyMMdd)"
}
$Parameters = @{
    Task = 'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Curriculum-v0'
    Checkpoint = $Checkpoint
    Iterations = $Iterations
    NumEnvs = $NumEnvs
    RunName = $RunName
    RewardMode = 'lerp'
    TaskWeight = 0.9
    AmpRewardCoefficient = 0.5
    CommandRangeX = @(-0.6, 0.8)
    CommandRangeY = @(-0.3, 0.3)
    CommandRangeYaw = @(-1.1, 1.1)
    PreserveAMP = $true
    DryRun = $DryRun.IsPresent
}
& (Join-Path $PSScriptRoot 'start_amp_flat_calibrated_short_run.ps1') @Parameters
