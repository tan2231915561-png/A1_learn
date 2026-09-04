@echo off
setlocal
set "GOGO_LOAD_OPTIMIZER=1"
set "GOGO_SAVE_INTERVAL=25"
if not defined GOGO_RUN_NAME set "GOGO_RUN_NAME=mixed_terrain_init_level3_from_flat_500it"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0gogo-learn\runtime_control.ps1" -Action train-start -Task "Gogo-A1-PACE-DreamWaQ-PaperRewards-MixedTerrain-InitLevel3-v0" -NumEnvs 4096 -Iterations 500 -Checkpoint "latest-flat-start"
endlocal
