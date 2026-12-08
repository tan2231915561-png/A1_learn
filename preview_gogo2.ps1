param(
    [ValidateSet('flat','rough')][string]$TerrainPreset = 'flat',
    [ValidateSet('cpu','cuda:0')][string]$Device = 'cpu',
    [double]$Kp = 5.0,
    [double]$Kd = 0.1,
    [int]$Steps = 0,
    [switch]$Headless,
    [switch]$Passive,
    [switch]$ShowCollisions,
    [switch]$CollisionOnly,
    [double]$FootRadiusMm,
    [double[]]$FootOffsetMm,
    [switch]$SaveCollisionEdits
)
$ErrorActionPreference = 'Stop'
$taskPython = 'D:/NVIDIA/env_isaaclab/Scripts/python.exe'
$taskScript = Join-Path $PSScriptRoot 'gogo-learn/tools/check_gogo2.py'
$taskRunId = [guid]::NewGuid().ToString()
$taskReport = Join-Path $PSScriptRoot 'gogo-learn/outputs/gogo2_load_check.json'
$taskArgs = @($taskScript, '--terrain', $TerrainPreset, '--device', $Device, '--kp', "$Kp", '--kd', "$Kd", '--steps', "$Steps", '--run-id', $taskRunId, '--output', $taskReport)
if($Passive) { $taskArgs += '--passive' }
if($ShowCollisions) { $taskArgs += '--show-collisions' }
if($CollisionOnly) { $taskArgs += '--collision-only' }
if($PSBoundParameters.ContainsKey('FootRadiusMm')) { $taskArgs += @('--foot-radius-mm', "$FootRadiusMm") }
if($PSBoundParameters.ContainsKey('FootOffsetMm')) {
    if($FootOffsetMm.Count -ne 3) { throw 'FootOffsetMm requires exactly X,Y,Z in millimeters' }
    $taskArgs += '--foot-offset-mm'
    foreach($gogoOffset in $FootOffsetMm) { $taskArgs += "$gogoOffset" }
}
if($SaveCollisionEdits) { $taskArgs += '--save-collision-edits' }
if($Headless) {
    if($Steps -eq 0) { $taskArgs[$taskArgs.IndexOf('--steps')+1] = '100' }
    $taskArgs += '--headless'
}
& $taskPython @taskArgs
if($LASTEXITCODE -ne 0) { throw "gogo2 preview/check exited with code $LASTEXITCODE" }
if(-not (Test-Path -LiteralPath $taskReport)) { throw 'gogo2 did not produce validation evidence' }
$taskEvidence = Get-Content -LiteralPath $taskReport -Raw | ConvertFrom-Json
if($taskEvidence.run_id -ne $taskRunId -or $taskEvidence.ok -ne $true) { throw 'gogo2 validation did not complete successfully; inspect the report/log' }
