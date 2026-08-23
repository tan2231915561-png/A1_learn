@echo off
setlocal

set "ROOT=%~dp0"
set "GOGO=%ROOT%gogo-learn"
set "ISAACLAB_PATH=D:\NVIDIA\IsaacLab"
set "PYTHON_EXE=D:\NVIDIA\env_isaaclab\Scripts\python.exe"
set "SNAPSHOT=D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot"
set "RUNTIME=D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\runtime\rsl_rl_3_0_1"
set "A1_PACE_REPOSITORY_ROOT=%SNAPSHOT%\pace-sim2real"
set "A1_PACE_FIT_MANIFEST=%A1_PACE_REPOSITORY_ROOT%\logs\pace\a1\26_08_13_14-55-03\a1_pace_fit_manifest.posthoc.json"
set "PACE_MEAN=%A1_PACE_REPOSITORY_ROOT%\logs\pace\a1\26_08_13_14-55-03\mean_199.pt"
set "PACE_SOURCE=%A1_PACE_REPOSITORY_ROOT%\source\pace_sim2real"
set "CHECKPOINT=%SNAPSHOT%\IsaacLab\logs\rsl_rl\a1_pace_dreamwaq_midrough_train\2026-08-13_18-32-29_a1_pace_dreamwaq_midrough_from_flatstart_b2a0b709_2048e_500it\model_998.pt"

if not exist "%PYTHON_EXE%" goto :missing_python
if not exist "%A1_PACE_FIT_MANIFEST%" goto :missing_manifest
if not exist "%PACE_MEAN%" goto :missing_mean
if not exist "%PACE_SOURCE%\pace_sim2real\utils\pace_actuator.py" goto :missing_pace
if not exist "%CHECKPOINT%" goto :missing_checkpoint

set "PYTHONPATH=%RUNTIME%;%PACE_SOURCE%;%GOGO%;%ISAACLAB_PATH%\scripts\reinforcement_learning\rsl_rl;%ROOT%A1_Base;%PYTHONPATH%"
set "OMNI_KIT_ACCEPT_EULA=YES"
set "GOGO_A1_LATENCY_MODEL=0"
set "GOGO_SKIP_EXPORT=1"

"%PYTHON_EXE%" "%GOGO%\training\validate_a1_pace_dreamwaq.py" "%CHECKPOINT%" || exit /b 1
if "%GOGO_VALIDATE_ONLY%"=="1" exit /b 0
"%PYTHON_EXE%" "%GOGO%\training\isaaclab_play.py" --task Gogo-A1-PACE-DreamWaQ-MidRough-Play-v0 --num_envs 1 --checkpoint "%CHECKPOINT%"
exit /b %ERRORLEVEL%

:missing_python
echo Missing Isaac Lab Python: %PYTHON_EXE%
exit /b 2
:missing_manifest
echo Missing PACE manifest: %A1_PACE_FIT_MANIFEST%
exit /b 2
:missing_mean
echo Missing PACE mean: %PACE_MEAN%
exit /b 2
:missing_pace
echo Missing official PACE package: %PACE_SOURCE%
exit /b 2
:missing_checkpoint
echo Missing DreamWaQ checkpoint: %CHECKPOINT%
exit /b 2
