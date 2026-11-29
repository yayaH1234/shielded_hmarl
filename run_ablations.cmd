@echo off
REM Runs the exploratory additions declared in PREREGISTRATION.md (note of 2026-11-23): about 2.5 to 6 hours
REM (longer when MATD3 keeps improving and trains on toward its cap of 1,000,000 steps).
REM Double-click this file. If it stops for any reason, double-click it again: it resumes where it stopped.
REM Keep the computer plugged in and the lid open. Do not start a second copy while one is running.
cd /d "%~dp0"
".venv\Scripts\python.exe" -u ablations.py --jobs 15 %*
echo.
echo Done (or stopped). The full log is in experiment_ablation\logs\ablations.log
pause
