param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('gui-start','gui-stop','train-start','train-stop','status')]
    [string]$Action,
    [int]$NumEnvs = 4096,
    [int]$Iterations = 300,
    [int]$SaveInterval = 0,
    [string]$Checkpoint = '',
    [string]$Task = 'Gogo-A1-PACE-DreamWaQ-Reference-v0',
    [double]$MinX = -1.0,
    [double]$MaxX = 1.0,
    [double]$MaxY = 0.60,
    [double]$MaxYaw = 1.0,
    [string]$TerrainTypes = '',
    [int]$TerrainRows = 5,
    [int]$TerrainCols = 5,
    [double]$TerrainDifficultyMin = -1.0,
    [double]$TerrainDifficultyMax = -1.0,
    [double]$AmpRewardCoef = -1.0,
    [switch]$ResetAmpNormalizer,
    [string]$TrainFixedCommand = '',
    [double]$TrainTerrainDifficultyMin = -1.0,
    [double]$TrainTerrainDifficultyMax = -1.0,
    [int]$GuiStartupTimeoutSeconds = 180,
    [switch]$Visualize
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$RuntimeDir = Join-Path $Root 'outputs\runtime'
$PythonExe = 'D:\NVIDIA\env_isaaclab\Scripts\python.exe'
$GuiScript = Join-Path $PSScriptRoot 'training\isaaclab_dreamwaq_teleop_follow.py'
$TrainScript = Join-Path $PSScriptRoot 'training\isaaclab_train.py'
$MinimalExperimentRoot = Join-Path $Root 'logs\rsl_rl\gogo_a1_pace_dreamwaq_minimal_from_scratch_v0'
$FlatStartExperimentRoot = Join-Path $Root 'logs\rsl_rl\gogo_a1_pace_dreamwaq_flat_start_online_rms_detached_v0'
$ReferenceExperimentRoot = Join-Path $Root 'logs\rsl_rl\gogo_a1_pace_dreamwaq_reference_v0'
$AmpExperimentRoot = Join-Path $Root 'logs\rsl_rl\gogo_a1_pace_dreamwaq_amp_continuation_v0'
$AmpReferenceExperimentRoot = Join-Path $Root 'logs\rsl_rl\gogo_a1_pace_dreamwaq_amp_v0'
$Dependencies = 'D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813'

New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null

function Set-RuntimeEnvironment {
    $env:ISAACLAB_PATH = 'D:\NVIDIA\IsaacLab'
    $env:A1_PACE_REPOSITORY_ROOT = Join-Path $Dependencies 'snapshot\pace-sim2real'
    $env:A1_PACE_FIT_MANIFEST = Join-Path $env:A1_PACE_REPOSITORY_ROOT 'logs\pace\a1\26_08_13_14-55-03\a1_pace_fit_manifest.posthoc.json'
    $env:PACE_MEAN = Join-Path $env:A1_PACE_REPOSITORY_ROOT 'logs\pace\a1\26_08_13_14-55-03\mean_199.pt'
    $env:OMNI_KIT_ACCEPT_EULA = 'YES'
    $env:GOGO_A1_LATENCY_MODEL = '0'
    $env:GOGO_SKIP_EXPORT = '1'
    $env:GOGO_REQUIRE_DREAMWAQ_RSL = '1'
    $runtime = Join-Path $Dependencies 'runtime\rsl_rl_3_0_1'
    if (-not (Test-Path (Join-Path $runtime 'rsl_rl\__init__.py'))) {
        throw "Reference RSL-RL runtime is missing: $runtime"
    }
    $env:GOGO_RSL_RL_RUNTIME = $runtime
    $paceSource = Join-Path $env:A1_PACE_REPOSITORY_ROOT 'source\pace_sim2real'
    $env:PYTHONPATH = "$runtime;$paceSource;$PSScriptRoot;$env:ISAACLAB_PATH\scripts\reinforcement_learning\rsl_rl"
}

function Get-OwnedProcesses([string]$ScriptPath) {
    $needle = $ScriptPath.ToLowerInvariant()
    return @(Get-CimInstance Win32_Process | Where-Object {
        $_.CommandLine -and $_.CommandLine.ToLowerInvariant().Contains($needle)
    })
}

function Resolve-LatestCheckpoint([string]$ExperimentRoot) {
    if (-not (Test-Path $ExperimentRoot)) {
        throw "DreamWaQ experiment root not found: $ExperimentRoot"
    }
    $runs = @(Get-ChildItem $ExperimentRoot -Directory | Sort-Object LastWriteTime -Descending)
    foreach ($run in $runs) {
        $models = @(
            Get-ChildItem $run.FullName -File -Filter 'model_*.pt' | ForEach-Object {
                if ($_.Name -match '^model_(\d+)\.pt$') {
                    [pscustomobject]@{ Path=$_.FullName; Iteration=[int]$Matches[1] }
                }
            } | Sort-Object Iteration -Descending
        )
        if ($models.Count -gt 0) { return [IO.Path]::GetFullPath($models[0].Path) }
    }
    throw "No numeric model checkpoint found under: $ExperimentRoot"
}

function Resolve-LatestMinimalCheckpoint {
    return Resolve-LatestCheckpoint $MinimalExperimentRoot
}

function Resolve-LatestFlatStartCheckpoint {
    return Resolve-LatestCheckpoint $FlatStartExperimentRoot
}

function Resolve-LatestReferenceCheckpoint {
    return Resolve-LatestCheckpoint $ReferenceExperimentRoot
}

function Resolve-LatestAmpCheckpoint {
    return Resolve-LatestCheckpoint $AmpExperimentRoot
}

function Resolve-LatestAmpReferenceCheckpoint {
    return Resolve-LatestCheckpoint $AmpReferenceExperimentRoot
}

function Resolve-RequestedCheckpoint([string]$Requested) {
    if (-not $Requested -or $Requested -eq 'latest') {
        if ($Task -match 'AMP-Reference') { return Resolve-LatestAmpReferenceCheckpoint }
        if ($Task -match 'AMP') { return Resolve-LatestAmpCheckpoint }
        if ($Task -match 'Reference') { return Resolve-LatestReferenceCheckpoint }
        return Resolve-LatestMinimalCheckpoint
    }
    if ($Requested -eq 'latest-reference') { return Resolve-LatestReferenceCheckpoint }
    if ($Requested -eq 'latest-minimal') { return Resolve-LatestMinimalCheckpoint }
    if ($Requested -eq 'latest-amp') { return Resolve-LatestAmpCheckpoint }
    if ($Requested -eq 'latest-amp-reference') { return Resolve-LatestAmpReferenceCheckpoint }
    if ($Requested -eq 'latest-flat-start') { return Resolve-LatestFlatStartCheckpoint }
    return [IO.Path]::GetFullPath($Requested)
}

function Get-ProcessTree([int]$RootProcessId) {
    $all = @(Get-CimInstance Win32_Process)
    $ids = [System.Collections.Generic.HashSet[int]]::new()
    [void]$ids.Add($RootProcessId)
    $changed = $true
    while ($changed) {
        $changed = $false
        foreach ($candidate in $all) {
            if ($ids.Contains([int]$candidate.ParentProcessId) -and -not $ids.Contains([int]$candidate.ProcessId)) {
                [void]$ids.Add([int]$candidate.ProcessId)
                $changed = $true
            }
        }
    }
    return @($all | Where-Object { $ids.Contains([int]$_.ProcessId) })
}

function Stop-ProcessTree([int]$RootProcessId) {
    $tree = @(Get-ProcessTree $RootProcessId | Sort-Object CreationDate -Descending)
    foreach ($process in $tree) {
        Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 800
}

function Stop-OwnedTree([string]$ScriptPath) {
    $owned = Get-OwnedProcesses $ScriptPath
    if ($owned.Count -eq 0) { return }
    $all = @(Get-CimInstance Win32_Process)
    $ids = [System.Collections.Generic.HashSet[int]]::new()
    foreach ($process in $owned) { [void]$ids.Add([int]$process.ProcessId) }
    $changed = $true
    while ($changed) {
        $changed = $false
        foreach ($process in $all) {
            if ($ids.Contains([int]$process.ParentProcessId) -and -not $ids.Contains([int]$process.ProcessId)) {
                [void]$ids.Add([int]$process.ProcessId)
                $changed = $true
            }
        }
    }
    $ordered = @($all | Where-Object { $ids.Contains([int]$_.ProcessId) } | Sort-Object CreationDate -Descending)
    foreach ($process in $ordered) { Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Milliseconds 800
    $remaining = Get-OwnedProcesses $ScriptPath
    if ($remaining.Count -gt 0) { throw "Failed to stop owned process(es): $($remaining.ProcessId -join ', ')" }
}

function Wait-ForMarker([System.Diagnostics.Process]$Process, [string]$LogPath, [string]$Marker, [int]$TimeoutSeconds) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (Test-Path $LogPath) {
            $match = Select-String -Path $LogPath -SimpleMatch $Marker -Quiet
            if ($match) { return $true }
        }
        if ($Process.HasExited) { return $false }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

function Wait-ForHeartbeatAdvance(
    [System.Diagnostics.Process]$Process,
    [string]$LogPath,
    [int]$TimeoutSeconds
) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    $firstStep = $null
    while ((Get-Date) -lt $deadline) {
        if (Test-Path $LogPath) {
            $latest = Select-String -Path $LogPath -Pattern 'GOGO_GUI_HEARTBEAT step=(\d+)' | Select-Object -Last 1
            if ($latest -and $latest.Line -match 'GOGO_GUI_HEARTBEAT step=(\d+)') {
                $step = [int]$Matches[1]
                if ($null -eq $firstStep) { $firstStep = $step }
                elseif ($step -gt $firstStep) { return $step }
            }
        }
        if ($Process.HasExited) { return -1 }
        Start-Sleep -Milliseconds 250
    }
    return -1
}

function Wait-ForIsaacWindow([System.Diagnostics.Process]$Process, [int]$TimeoutSeconds) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) { return $null }
        foreach ($candidate in (Get-ProcessTree $Process.Id)) {
            $windowProcess = Get-Process -Id $candidate.ProcessId -ErrorAction SilentlyContinue
            if ($windowProcess -and $windowProcess.MainWindowTitle -eq 'Isaac Sim 5.1.0' -and $windowProcess.Responding) {
                return $windowProcess
            }
        }
        Start-Sleep -Milliseconds 500
    }
    return $null
}

function Start-Gui {
    Stop-OwnedTree $GuiScript
    Set-RuntimeEnvironment
    $selectedCheckpoint = Resolve-RequestedCheckpoint $Checkpoint
    if (-not (Test-Path $selectedCheckpoint)) { throw "Checkpoint not found: $selectedCheckpoint" }
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $stdout = Join-Path $RuntimeDir "gui_$stamp.out.log"
    $stderr = Join-Path $RuntimeDir "gui_$stamp.err.log"
    $arguments = @(
        $GuiScript, '--task', $Task, '--num_envs', '1',
        '--checkpoint', $selectedCheckpoint, '--max-x', "$MaxX", '--max-y', "$MaxY", '--max-yaw', "$MaxYaw",
        '--min-x', "$MinX", '--camera-distance', '1.4', '--camera-height', '0.45', '--camera-target-height', '0.18',
        '--camera-focal-length', '16.0', '--terrain-rows', "$TerrainRows", '--terrain-cols', "$TerrainCols"
    )
    if ($TerrainTypes) {
        $arguments += @('--terrain-types', $TerrainTypes)
    }
    $hasTerrainDifficultyMin = $TerrainDifficultyMin -ge 0.0
    $hasTerrainDifficultyMax = $TerrainDifficultyMax -ge 0.0
    if ($hasTerrainDifficultyMin -or $hasTerrainDifficultyMax) {
        if (-not ($hasTerrainDifficultyMin -and $hasTerrainDifficultyMax)) {
            throw 'TerrainDifficultyMin and TerrainDifficultyMax must be supplied together.'
        }
        if ($TerrainDifficultyMin -gt $TerrainDifficultyMax) {
            throw 'TerrainDifficultyMin cannot exceed TerrainDifficultyMax.'
        }
        $arguments += @(
            '--terrain-difficulty-min', "$TerrainDifficultyMin",
            '--terrain-difficulty-max', "$TerrainDifficultyMax"
        )
    }
    $process = Start-Process -FilePath $PythonExe -ArgumentList $arguments -WorkingDirectory $Root -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    try {
        @{ pid=$process.Id; script=$GuiScript; task=$Task; checkpoint=$selectedCheckpoint; stdout=$stdout; stderr=$stderr; verified=$false; started=(Get-Date).ToString('o') } |
            ConvertTo-Json | Set-Content -Path (Join-Path $RuntimeDir 'gui.json') -Encoding UTF8
        if (-not (Wait-ForMarker $process $stdout 'GOGO_GUI_READY' $GuiStartupTimeoutSeconds)) {
            throw 'DreamWaQ GUI did not reach readiness handshake.'
        }
        $heartbeatStep = Wait-ForHeartbeatAdvance $process $stdout 15
        if ($heartbeatStep -lt 0) {
            throw "DreamWaQ GUI did not produce advancing heartbeats. log=$stdout"
        }
        $windowProcess = Wait-ForIsaacWindow $process 30
        if ($null -eq $windowProcess) {
            throw "DreamWaQ GUI has no responsive Isaac Sim window. log=$stdout"
        }
        @{
            pid=$process.Id
            window_pid=$windowProcess.Id
            window_title=$windowProcess.MainWindowTitle
            script=$GuiScript
            task=$Task
            checkpoint=$selectedCheckpoint
            heartbeat_step=$heartbeatStep
            stdout=$stdout
            stderr=$stderr
            verified=$true
            started=(Get-Date).ToString('o')
        } | ConvertTo-Json | Set-Content -Path (Join-Path $RuntimeDir 'gui.json') -Encoding UTF8
        Write-Host "GUI verified. PID=$($process.Id) windowPID=$($windowProcess.Id) step=$heartbeatStep checkpoint=$selectedCheckpoint"
    }
    catch {
        Stop-ProcessTree $process.Id
        Write-Host 'GUI startup failed. Last output:'
        if (Test-Path $stdout) { Get-Content $stdout -Tail 40 }
        if (Test-Path $stderr) { Get-Content $stderr -Tail 20 }
        throw
    }
}

function Start-Training {
    Stop-OwnedTree $TrainScript
    Set-RuntimeEnvironment
    Remove-Item Env:GOGO_RESUME_PATH -ErrorAction SilentlyContinue
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $stdout = Join-Path $RuntimeDir "train_$stamp.out.log"
    $stderr = Join-Path $RuntimeDir "train_$stamp.err.log"
    if ($AmpRewardCoef -ge 0.0) {
        $env:GOGO_AMP_REWARD_COEF = "$AmpRewardCoef"
    } else {
        Remove-Item Env:GOGO_AMP_REWARD_COEF -ErrorAction SilentlyContinue
    }
    if ($ResetAmpNormalizer) {
        $env:GOGO_AMP_NORMALIZER_RESET = '1'
    } else {
        Remove-Item Env:GOGO_AMP_NORMALIZER_RESET -ErrorAction SilentlyContinue
    }
    if ($TrainFixedCommand) {
        $env:GOGO_FIXED_COMMAND = $TrainFixedCommand
    } else {
        Remove-Item Env:GOGO_FIXED_COMMAND -ErrorAction SilentlyContinue
    }
    $hasTrainDifficultyMin = $TrainTerrainDifficultyMin -ge 0.0
    $hasTrainDifficultyMax = $TrainTerrainDifficultyMax -ge 0.0
    if ($hasTrainDifficultyMin -or $hasTrainDifficultyMax) {
        if (-not ($hasTrainDifficultyMin -and $hasTrainDifficultyMax)) {
            throw 'TrainTerrainDifficultyMin and TrainTerrainDifficultyMax must be supplied together.'
        }
        if ($TrainTerrainDifficultyMin -gt $TrainTerrainDifficultyMax -or $TrainTerrainDifficultyMax -gt 1.0) {
            throw 'Training terrain difficulty must satisfy 0 <= min <= max <= 1.'
        }
        $env:GOGO_TERRAIN_DIFFICULTY_MIN = "$TrainTerrainDifficultyMin"
        $env:GOGO_TERRAIN_DIFFICULTY_MAX = "$TrainTerrainDifficultyMax"
    } else {
        Remove-Item Env:GOGO_TERRAIN_DIFFICULTY_MIN -ErrorAction SilentlyContinue
        Remove-Item Env:GOGO_TERRAIN_DIFFICULTY_MAX -ErrorAction SilentlyContinue
    }
    $env:GOGO_SAVE_INTERVAL = if ($SaveInterval -gt 0) {
        "$SaveInterval"
    } elseif ($env:GOGO_SAVE_INTERVAL) {
        $env:GOGO_SAVE_INTERVAL
    } elseif ($Task -match 'Reference') {
        '500'
    } else {
        '25'
    }
    if (-not $env:GOGO_RUN_NAME) { $env:GOGO_RUN_NAME = "controlled_${NumEnvs}e_${Iterations}it_$stamp" }
    $seed = if ($env:GOGO_SEED) { $env:GOGO_SEED } else { '42' }
    $arguments = @($TrainScript, '--task', $Task, '--num_envs', "$NumEnvs", '--max_iterations', "$Iterations", '--seed', "$seed")
    if (-not $Visualize) { $arguments += '--headless' }
    if ($Checkpoint) {
        $resume = Resolve-RequestedCheckpoint $Checkpoint
        if (-not (Test-Path $resume)) { throw "Checkpoint not found: $resume" }
        $env:GOGO_RESUME_PATH = $resume
        $arguments += @('--resume', '--checkpoint', $resume)
    }
    $startOptions = @{
        FilePath = $PythonExe
        ArgumentList = $arguments
        WorkingDirectory = $Root
        RedirectStandardOutput = $stdout
        RedirectStandardError = $stderr
        PassThru = $true
    }
    if (-not $Visualize) { $startOptions.WindowStyle = 'Hidden' }
    $process = Start-Process @startOptions
    @{ pid=$process.Id; script=$TrainScript; task=$Task; checkpoint=$Checkpoint; stdout=$stdout; stderr=$stderr; started=(Get-Date).ToString('o') } |
        ConvertTo-Json | Set-Content -Path (Join-Path $RuntimeDir 'train.json') -Encoding UTF8
    if (-not (Wait-ForMarker $process $stdout 'Learning iteration' 90)) {
        Stop-OwnedTree $TrainScript
        if (Test-Path $stdout) { Get-Content $stdout -Tail 40 }
        if (Test-Path $stderr) { Get-Content $stderr -Tail 20 }
        throw 'DreamWaQ training did not reach its first iteration.'
    }
    Write-Host "Training running. PID=$($process.Id) log=$stdout"
}

function Show-Status {
    foreach ($kind in @('gui','train')) {
        $statePath = Join-Path $RuntimeDir "$kind.json"
        if (-not (Test-Path $statePath)) { Write-Host "${kind}: no state"; continue }
        $state = Get-Content $statePath -Raw | ConvertFrom-Json
        $alive = $null -ne (Get-Process -Id $state.pid -ErrorAction SilentlyContinue)
        $last = if (Test-Path $state.stdout) { (Get-Content $state.stdout -Tail 1) } else { '<no log>' }
        Write-Host "${kind}: pid=$($state.pid) alive=$alive verified=$($state.verified) checkpoint=$($state.checkpoint)"
        Write-Host "  log=$($state.stdout)"
        Write-Host "  last=$last"
    }
}

switch ($Action) {
    'gui-start' { Start-Gui }
    'gui-stop' { Stop-OwnedTree $GuiScript; Write-Host 'GUI stopped; no owned process remains.' }
    'train-start' { Start-Training }
    'train-stop' { Stop-OwnedTree $TrainScript; Write-Host 'Training stopped; no owned process remains.' }
    'status' { Show-Status }
}
