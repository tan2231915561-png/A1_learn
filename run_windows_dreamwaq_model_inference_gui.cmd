@echo off
setlocal
set "PYTHON_EXE=D:\NVIDIA\env_isaaclab\Scripts\python.exe"
set "SCRIPT=%~dp0gogo-learn\model_inference_gui.py"
if not exist "%PYTHON_EXE%" (
    echo Missing Isaac Lab Python: %PYTHON_EXE%
    exit /b 2
)
"%PYTHON_EXE%" "%SCRIPT%"
