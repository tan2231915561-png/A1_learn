[CmdletBinding()]
param(
    [ValidateSet('flat','rough')][string]$TerrainPreset = 'flat',
    [double]$MinX = -0.12,
    [double]$MaxX = 0.12,
    [double]$MaxY = 0.048,
    [double]$MaxYaw = 0.50,
    [ValidatePattern('^(cpu|cuda(:[0-9]+)?)$')][string]$Device = 'cpu',
    [string]$Checkpoint = (Join-Path $PSScriptRoot '../../assets/gogo2/models/gogo2_dreamwaq_phase_free_epoch10.pt'),
    [switch]$Headless,
    [ValidateRange(0, 100000)][int]$Steps = 0,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$task = if ($TerrainPreset -eq 'flat') { 'Gogo2-DreamWaQ-Supervised-Flat-v0' } else { 'Gogo2-DreamWaQ-Rough-v0' }
$env:GOGO2_MOTOR_MODEL = 'bam_m2'
& (Join-Path $PSScriptRoot '../start_dreamwaq_flat_wasd.ps1') -Task $task -Checkpoint $Checkpoint `
    -TerrainPreset $TerrainPreset -ControlMode keyboard -YawControl direct -Device $Device `
    -MinX $MinX -MaxX $MaxX -MaxY $MaxY -MaxYaw $MaxYaw -Headless:$Headless -Steps $Steps -DryRun:$DryRun
