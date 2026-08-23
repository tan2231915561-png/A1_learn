@echo off
setlocal

set "ROOT=%~dp0"
set "GOGO=%ROOT%gogo-learn"
set "PYTHON_EXE=D:\NVIDIA\env_isaaclab\Scripts\python.exe"
set "DEPENDENCIES=D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813"
set "RUNTIME=%DEPENDENCIES%\runtime\rsl_rl_3_0_1"
set "PACE_SOURCE=%DEPENDENCIES%\snapshot\pace-sim2real\source\pace_sim2real"

if not exist "%PYTHON_EXE%" goto :missing_python
if not exist "%RUNTIME%\rsl_rl\__init__.py" goto :missing_runtime
if not exist "%PACE_SOURCE%\pace_sim2real\utils\pace_actuator.py" goto :missing_pace

set "PYTHONPATH=%RUNTIME%;%PACE_SOURCE%;%GOGO%;%PYTHONPATH%"
set "OMNI_KIT_ACCEPT_EULA=YES"
pushd "%GOGO%"
"%PYTHON_EXE%" -m unittest discover -s tests -p "test_*.py"
set "TEST_EXIT=%ERRORLEVEL%"
popd
exit /b %TEST_EXIT%

:missing_python
echo Missing Isaac Lab Python: %PYTHON_EXE%
exit /b 2
:missing_runtime
echo Missing frozen RSL-RL 3.0.1 runtime: %RUNTIME%
exit /b 2
:missing_pace
echo Missing official PACE package: %PACE_SOURCE%
exit /b 2
