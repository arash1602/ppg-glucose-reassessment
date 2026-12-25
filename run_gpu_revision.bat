@echo off
REM Runs the two GPU analyses of the revision one after the other (about 5-7 h on the RTX 4050).
REM Keep the laptop plugged in and prevent sleep while it runs.
cd /d "%~dp0"
echo [1/2] Skin-thickness Monte Carlo runs
call simulation\run_thickness_sensitivity.bat < nul
echo [2/2] ResNet34-1D, 0.4 s vs 0.8 s peak spacing
call code\run_peak08.bat < nul
echo ALL DONE %date% %time% > results\gpu_revision_done.txt
echo ALL DONE
pause
