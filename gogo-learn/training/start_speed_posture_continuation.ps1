param(
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [ValidateRange(1,100000)][int]$Iterations=1500,
    [ValidateRange(1,16384)][int]$NumEnvs=4096,
    [string]$RunName='',
    [switch]$TerrainPosture,
    [switch]$RepairAirtime,
    [switch]$DisableHipPenalty,
    [ValidateRange(0.0,1.0)][double]$FlatRatio=0.25,
    [ValidateSet('Mixed','FlatRough')][string]$TerrainPreset='Mixed',
    [switch]$HeadingControl,
    [switch]$ContactSlip,
    [ValidateScript({ -not [double]::IsNaN($_) -and -not [double]::IsInfinity($_) -and $_ -lt 0 })]
    [double]$ContactSlipWeight=-0.1,
    [ValidateRange(0.13,10.0)][double]$MaxYaw=1.3,
    [switch]$IndependentRewardWeights,
    [ValidateRange(0.0,100.0)][double]$TaskWeight=0.8,
    [ValidateRange(0.0,100.0)][double]$AmpWeight=0.7,
    [switch]$DryRun
)
$ErrorActionPreference='Stop'
$taskRepo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$taskCheckpoint=(Resolve-Path -LiteralPath $Checkpoint).Path
if (-not (Test-Path -LiteralPath $taskCheckpoint -PathType Leaf)) { throw 'Checkpoint must be a file.' }
if ($ContactSlip -and -not $TerrainPosture) { throw 'ContactSlip requires TerrainPosture recovery gates.' }
if (-not $RunName) {
    $model=[IO.Path]::GetFileNameWithoutExtension($taskCheckpoint)
    $RunName="from_${model}_simplevx2_airtime_height10_posture_yaw025_${Iterations}it_$(Get-Date -Format yyyyMMdd_HHmmss)"
    if ($TerrainPosture) {
        $RunName="from_${model}_simpleposture_recovery_${Iterations}it_$(Get-Date -Format yyyyMMdd_HHmmss)"
    }
}
if ($RunName -notmatch '^[A-Za-z0-9_-]+$') { throw 'RunName must contain only letters, digits, underscores or hyphens.' }
$taskOutput=Join-Path $taskRepo "outputs\$(Get-Date -Format yyyy-MM-dd)\$RunName"
$taskArguments=@('-u',(Join-Path $taskRepo 'training\isaaclab_train.py'),
    '--task','Gogo-A1-PACE-DreamWaQ-AMP-Terrain-VariableTread-ZeroOffset-v0',
    '--num_envs',[string]$NumEnvs,'--headless','--max_iterations',[string]$Iterations,
    '--seed','42','--run_name',$RunName,
    'env.curriculum.command_velocity.params.max_range_x=[-1.0,1.2]',
    'env.rewards.stumble.weight=-0.125',
    'env.rewards.track_lin_vel_xy_exp.weight=2.48832',
    'env.rewards.track_lin_vel_xy_exp.params.std=0.20',
    'env.rewards.track_lin_vel_xy_exp.params.std_y=0.20',
    'env.rewards.action_rate_l2.weight=-0.01',
    'env.rewards.action_smoothness.weight=-0.01',
    'env.rewards.base_height_l2.weight=-10.0',
    'env.rewards.flat_orientation_l2.weight=-1.0',
    'env.rewards.ang_vel_xy_l2.weight=-0.60',
    'env.rewards.track_ang_vel_z_exp.params.std=0.25')
$taskDeps='D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813'
$taskPace=Join-Path $taskDeps 'snapshot\pace-sim2real'
$taskRuntime=Join-Path $taskDeps 'runtime\rsl_rl_3_0_1'
$taskEnv=[ordered]@{
    ISAACLAB_PATH='D:\NVIDIA\IsaacLab'
    A1_PACE_REPOSITORY_ROOT=$taskPace
    A1_PACE_FIT_MANIFEST=(Join-Path $taskPace 'logs\pace\a1\26_08_13_14-55-03\a1_pace_fit_manifest.posthoc.json')
    PACE_MEAN=(Join-Path $taskPace 'logs\pace\a1\26_08_13_14-55-03\mean_199.pt')
    OMNI_KIT_ACCEPT_EULA='YES'
    GOGO_A1_LATENCY_MODEL='0'
    GOGO_SKIP_EXPORT='1'
    GOGO_REQUIRE_DREAMWAQ_RSL='1'
    GOGO_RSL_RL_RUNTIME=$taskRuntime
    PYTHONPATH="$taskRuntime;$taskPace\source\pace_sim2real;$taskRepo;D:\NVIDIA\IsaacLab\scripts\reinforcement_learning\rsl_rl"
    GOGO_RESUME_PATH=$taskCheckpoint
    GOGO_LOAD_OPTIMIZER='1'
    GOGO_AMP_ENABLED='1'
    GOGO_FEET_AIR_TIME_WEIGHT='1.0'
    GOGO_FEET_AIR_TIME_THRESHOLD='0.5'
    GOGO_AMP_BASE_CONTACT_DURATION_S='1.0'
    GOGO_AMP_RESET_DISCRIMINATOR='0'
    GOGO_AMP_NORMALIZER_RESET='0'
    GOGO_AMP_OPTIMIZER_RESET='0'
    GOGO_AMP_REPLAY_RESET='0'
    GOGO_AMP_REWARD_MODE='lerp'
    GOGO_AMP_TASK_REWARD_LERP='0.8'
    GOGO_AMP_REWARD_COEF='0.5'
    GOGO_REWARD_PROFILE='terrain_go2_tracking_no_hip_lin144'
    GOGO_AMP_MANIFEST=(Join-Path $taskRepo 'data\amp\a1_pace_mpc_actual_complete_ramps_20261008_015343\manifest.json')
    GOGO_AMP_FILTER_ABNORMAL_FRAMES='1'
    GOGO_SAVE_INTERVAL='100'
    GOGO_AMP_BATCH_SIZE='24576'
    GOGO_AMP_REPLAY_BUFFER_SIZE='1000000'
    GOGO_NUM_STEPS_PER_ENV='24'
    GOGO_NUM_LEARNING_EPOCHS='5'
    GOGO_NUM_MINI_BATCHES='4'
    GOGO_AMP_FEATURE_ABLATION='full'
    GOGO_AMP_EXCLUDE_STAND='0'
    GOGO_COMMAND_RANGE_X='-1,1.2'
    GOGO_COMMAND_RANGE_SIMPLE_X='-2,2'
    GOGO_COMMAND_RANGE_Y='-0.3,0.3'
    GOGO_COMMAND_RANGE_YAW=('-'+$MaxYaw.ToString('R',[Globalization.CultureInfo]::InvariantCulture)+','+$MaxYaw.ToString('R',[Globalization.CultureInfo]::InvariantCulture))
    GOGO_TERRAIN_FLAT_RATIO=$FlatRatio.ToString('R',[Globalization.CultureInfo]::InvariantCulture)
    GOGO_TERRAIN_NUM_COLS='200'
    GOGO_TERRAIN_MAX_INIT_LEVEL='2'
    GOGO_FAST_TRAINING_DIAGNOSTICS='1'
    GOGO_FAST_HISTORY_BUFFERS='1'
}
if ($TerrainPosture) {
    $taskEnv['GOGO_TERRAIN_POSTURE']='1'
    $taskEnv['GOGO_SAVE_INTERVAL']='20'
}
if ($RepairAirtime) {
    $taskEnv['GOGO_FEET_AIR_TIME_MODE']='omnidirectional_positive'
    $taskEnv['GOGO_FEET_AIR_TIME_THRESHOLD']='0.20'
    $taskEnv['GOGO_FEET_AIR_TIME_MAX']='0.35'
    $taskEnv['GOGO_FEET_AIR_TIME_LINEAR_THRESHOLD']='0.05'
    $taskEnv['GOGO_FEET_AIR_TIME_YAW_THRESHOLD']='0.10'
}
if ($DisableHipPenalty) { $taskEnv['GOGO_DISABLE_HIP_PENALTIES']='1' }
if ($HeadingControl) { $taskEnv['GOGO_HEADING_CONTROL']='1' }
if ($ContactSlip) {
    $taskEnv['GOGO_CONTACT_SLIP_WEIGHT']=$ContactSlipWeight.ToString('R',[Globalization.CultureInfo]::InvariantCulture)
}
if ($TerrainPreset -eq 'FlatRough') {
    $taskEnv['GOGO_TRAIN_TERRAIN_PRESET']='flat_rough'
    $taskEnv['GOGO_TERRAIN_NUM_COLS']='20'
}
if ($IndependentRewardWeights) {
    $taskEnv['GOGO_AMP_REWARD_MODE']='weighted'
    $taskEnv['GOGO_AMP_TASK_REWARD_WEIGHT']=$TaskWeight.ToString('R',[Globalization.CultureInfo]::InvariantCulture)
    $taskEnv['GOGO_AMP_STYLE_REWARD_WEIGHT']=$AmpWeight.ToString('R',[Globalization.CultureInfo]::InvariantCulture)
}
$taskLaunch=[ordered]@{
    repo=$taskRepo; initial_checkpoint=$taskCheckpoint
    source_checkpoint_sha256=(Get-FileHash -LiteralPath $taskCheckpoint -Algorithm SHA256).Hash.ToLowerInvariant()
    run_name=$RunName; budget_iterations=$Iterations; num_envs=$NumEnvs
    output=$taskOutput; arguments=$taskArguments; environment=$taskEnv
    automatic_scheduling_allowed=$false
    terrain_posture_enabled=[bool]$TerrainPosture
    repaired_airtime_enabled=[bool]$RepairAirtime
    hip_penalties_disabled=[bool]$DisableHipPenalty
    flat_ratio=$FlatRatio
    terrain_preset=$TerrainPreset
    heading_control_enabled=[bool]$HeadingControl
    contact_slip_enabled=[bool]$ContactSlip
    contact_slip_weight=$(if ($ContactSlip) { $ContactSlipWeight } else { $null })
    yaw_limit=$MaxYaw
    stdout=(Join-Path $taskOutput 'training.out.log'); stderr=(Join-Path $taskOutput 'training.err.log')
}
if ($DryRun) { $taskLaunch | ConvertTo-Json -Depth 6; return }
$taskMutex=[System.Threading.Mutex]::new($false,'Local\A1SpeedPostureTrainingLaunch')
if (-not $taskMutex.WaitOne(0)) { throw 'Another continuation launch is in progress.' }
try {
    $active=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'isaaclab_train\.py' })
    if ($active.Count) { throw 'A trainer is already running.' }
    if (Test-Path -LiteralPath $taskOutput) { throw 'Experiment output already exists; use a new RunName.' }
    New-Item -ItemType Directory -Path $taskOutput | Out-Null
    # Avoid inheriting unrelated experiment overrides into this defined continuation.
    Get-ChildItem Env:GOGO_* | ForEach-Object { Remove-Item -LiteralPath ('Env:'+$_.Name) }
    foreach ($entry in $taskEnv.GetEnumerator()) { Set-Item -LiteralPath ('Env:'+$entry.Key) -Value $entry.Value }
    $process=Start-Process -FilePath 'D:\NVIDIA\env_isaaclab\Scripts\python.exe' -ArgumentList $taskArguments -WorkingDirectory $taskRepo -WindowStyle Hidden -RedirectStandardOutput $taskLaunch.stdout -RedirectStandardError $taskLaunch.stderr -PassThru
    $taskLaunch.PID=$process.Id
    $taskLaunch | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $taskOutput 'launch.json') -Encoding UTF8
    $taskLaunch | ConvertTo-Json -Depth 6
} finally { $taskMutex.ReleaseMutex(); $taskMutex.Dispose() }
