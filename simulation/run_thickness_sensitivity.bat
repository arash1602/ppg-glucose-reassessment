@echo off
REM Skin-thickness sensitivity (reviewer analysis). Needs the NVIDIA GPU.
REM Four extra Monte Carlo sweeps (78 wavelengths, 3 batches each, about 35-45 min each on an RTX 4050):
REM dermis 0.6, 1.2 and 1.5 mm, epidermis 0.2 mm (main model: epidermis 0.1 mm, dermis 1.0 mm).
REM Output: results_thick_*\ and results_extended\thickness_*.csv
setlocal
call C:\glucose_venv\Scripts\activate.bat
cd /d "%~dp0"
python -m pip install --quiet pmcx pyyaml
set GLU_SIM_BATCHES=3
call :run derm06 0.1 0.6 || goto :err
call :run derm12 0.1 1.2 || goto :err
call :run derm15 0.1 1.5 || goto :err
call :run epi02 0.2 1.0 || goto :err
python src\analysis\thickness_sensitivity.py || goto :err
echo DONE. Send results_extended\thickness_sensitivity.csv and results_extended\thickness_as_confounder.csv
pause
exit /b 0
:run
echo ==== %1: epidermis %2 mm, dermis %3 mm  %time%
set GLU_EPI_MM=%2
set GLU_DERM_MM=%3
set GLU_SIM_OUT=results_thick_%1
if not exist results_thick_%1\mean_metrics\Metric_Mean_power_dB.csv python src\main_extended.py || exit /b 1
python src\analysis\physio_confounders.py results_thick_%1 || exit /b 1
exit /b 0
:err
echo FAILED - see the error text above.
pause
exit /b 1
