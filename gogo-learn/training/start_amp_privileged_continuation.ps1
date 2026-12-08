param(
    [Parameter(Mandatory = $true)][string]$Checkpoint,
    [ValidateSet('critic', 'sampled')][string]$Stage = 'sampled',
    [int]$Iterations = 500,
    [int]$NumEnvs = 1024,
    [string]$RunName = '',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$Task = 'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-v0'
if ($Stage -eq 'sampled') { $Task = 'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-Sampled-v0' }
if (-not $RunName) { $RunName = "critic261_${Stage}_task09_amp01_${Iterations}it_$(Get-Date -Format yyyyMMdd)" }
& (Join-Path $PSScriptRoot 'start_amp_flat_calibrated_short_run.ps1') `
    -Task $Task -Checkpoint $Checkpoint -Iterations $Iterations -NumEnvs $NumEnvs `
    -RewardMode lerp -TaskWeight 0.9 -AmpRewardCoefficient 0.5 -PreserveAMP -ResetOptimizers `
    -RewardProfile flat_go2_calibrated `
    -CommandRangeX @(-0.6, 0.8) -CommandRangeY @(-0.3, 0.3) -CommandRangeYaw @(-1.1, 1.1) `
    -RunName $RunName -DryRun:$DryRun
