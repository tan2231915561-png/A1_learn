@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0gogo-learn\runtime_control.ps1" -Action gui-start -Task "Gogo-A1-PACE-DreamWaQ-AMP-Play-v0" -Checkpoint "latest-amp" -MinX -1.0 -MaxX 1.0 -MaxY 1.0 -MaxYaw 1.0 -GuiStartupTimeoutSeconds 180
endlocal
