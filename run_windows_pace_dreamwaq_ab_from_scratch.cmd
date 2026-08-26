@echo off
setlocal

set "ROOT=%~dp0"
set "GOGO=%ROOT%gogo-learn"
set "ISAACLAB_PATH=D:\NVIDIA\IsaacLab"
set "PYTHON_EXE=D:\NVIDIA\env_isaaclab\Scripts\python.exe"
set "DEPENDENCIES=D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813"
set "RUNTIME=%DEPENDENCIES%\runtime\rsl_rl_3_0_1"
set "A1_PACE_REPOSITORY_ROOT=%DEPENDENCIES%\snapshot\pace-sim2real"
set "A1_PACE_FIT_MANIFEST=%A1_PACE_REPOSITORY_ROOT%\logs\pace\a1\26_08_13_14-55-03\a1_pace_fit_manifest.posthoc.json"
set "PACE_SOURCE=%A1_PACE_REPOSITORY_ROOT%\source\pace_sim2real"

set "GOGO_AB_MODE=%~1"
if not defined GOGO_AB_MODE set "GOGO_AB_MODE=online_rms"
if not defined GOGO_NUM_ENVS set "GOGO_NUM_ENVS=16"
if not defined GOGO_MAX_ITERATIONS set "GOGO_MAX_ITERATIONS=2"
if not defined GOGO_SEED set "GOGO_SEED=42"

if /I "%GOGO_AB_MODE%"=="online_rms" set "GOGO_TASK=Gogo-A1-PACE-DreamWaQ-FlatStart-OnlineRMS-v0"
if /I "%GOGO_AB_MODE%"=="fixed_scale" set "GOGO_TASK=Gogo-A1-PACE-DreamWaQ-FlatStart-FixedScale-v0"
if not defined GOGO_TASK goto :invalid_mode

if not exist "%PYTHON_EXE%" goto :missing_python
if not exist "%RUNTIME%\rsl_rl\__init__.py" goto :missing_runtime
if not exist "%A1_PACE_FIT_MANIFEST%" goto :missing_manifest
if not exist "%PACE_SOURCE%\pace_sim2real\utils\pace_actuator.py" goto :missing_pace

set "PYTHONPATH=%RUNTIME%;%PACE_SOURCE%;%GOGO%;%ISAACLAB_PATH%\scripts\reinforcement_learning\rsl_rl;%ROOT%A1_Base;%PYTHONPATH%"
set "OMNI_KIT_ACCEPT_EULA=YES"
set "GOGO_A1_LATENCY_MODEL=0"
set "GOGO_SAVE_INTERVAL=25"
set "GOGO_RUN_NAME=from_scratch_%GOGO_AB_MODE%_seed%GOGO_SEED%_%GOGO_NUM_ENVS%e_%GOGO_MAX_ITERATIONS%it"

if "%GOGO_VALIDATE_ONLY%"=="1" exit /b 0
"%PYTHON_EXE%" "%GOGO%\training\isaaclab_train.py" --task %GOGO_TASK% --num_envs %GOGO_NUM_ENVS% --max_iterations %GOGO_MAX_ITERATIONS% --headless --seed %GOGO_SEED% --run_name "%GOGO_RUN_NAME%"
exit /b %ERRORLEVEL%

:invalid_mode
echo Mode must be online_rms or fixed_scale.
exit /b 2
:missing_python
echo Missing Isaac Lab Python: %PYTHON_EXE%
exit /b 2
:missing_runtime
echo Missing frozen RSL-RL runtime: %RUNTIME%
exit /b 2
:missing_manifest
echo Missing PACE manifest: %A1_PACE_FIT_MANIFEST%
exit /b 2
:missing_pace
echo Missing official PACE package: %PACE_SOURCE%
exit /b 2
