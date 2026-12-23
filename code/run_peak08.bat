@echo off
REM ResNet34-1D with the original minimum peak spacing of 0.8 s (reviewer analysis, needs the GPU).
REM Uses the raw windows of step 1 (C:\glucose_data\vitaldb_raw) and writes a separate processed folder,
REM so the main results are not touched. About 1-2 h on an RTX 4050 laptop GPU.
REM Output: results\runs.jsonl (runs tagged peak08) and results\run_peak08_log.txt
setlocal
call C:\glucose_venv\Scripts\activate.bat
cd /d "%~dp0"
set GLU_PEAK_DIST_S=0.8
set GLU_PROC_SUBDIR=processed_peak08
set LOG=%~dp0..\results\run_peak08_log.txt
echo ==== start %date% %time% >> "%LOG%"
echo [1/3] Preprocessing with 0.8 s peak spacing
python 02_preprocess.py --workers 6 >> "%LOG%" 2>&1 || goto :err
echo [2/3] ResNet34-1D, random segment split (protocol of the original study)
python 03_train_eval.py --model resnet34 --input beat --split leaky --tag peak08 >> "%LOG%" 2>&1 || goto :err
echo [3/3] ResNet34-1D, person-level split
python 03_train_eval.py --model resnet34 --input beat --split subject --tag peak08 >> "%LOG%" 2>&1 || goto :err
echo ==== done %date% %time% >> "%LOG%"
echo DONE. Send results\runs.jsonl and results\run_peak08_log.txt
pause
exit /b 0
:err
echo FAILED - see results\run_peak08_log.txt
pause
exit /b 1
