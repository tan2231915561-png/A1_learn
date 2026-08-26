@echo off
setlocal
set "PYTHON_EXE=D:\NVIDIA\env_isaaclab\Scripts\python.exe"
set "SCRIPT=%~dp0gogo-learn\model_inference_gui.py"
if not exist "%PYTHON_EXE%" (
    echo Missing Isaac Lab Python: %PYTHON_EXE%
    exit /b 2
)
set "DEFAULT_CHECKPOINT=%~dp0logs\rsl_rl\gogo_a1_pace_dreamwaq_flat_start_online_rms_v0\2026-08-27_00-29-24_from_scratch_online_rms_seed42_4096e_200it\model_199.pt"
if exist "%DEFAULT_CHECKPOINT%" (
    "%PYTHON_EXE%" "%SCRIPT%" --checkpoint "%DEFAULT_CHECKPOINT%"
) else (
    "%PYTHON_EXE%" "%SCRIPT%"
)
