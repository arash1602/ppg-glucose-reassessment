@echo off
REM ResNet34-1D with the original minimum peak spacing of 0.8 s against 0.4 s (reviewer analysis, GPU).
REM Same raw windows, same patient folds (folds file copied from the main run), same training settings
REM and seeds; only the peak spacing differs. Readings that fall below 10 beats at 0.8 s drop out.
REM Uses C:\glucose_data\vitaldb_raw; writes C:\glucose_data\processed_peak08 (main results untouched).
REM About 2-4 h on an RTX 4050 laptop GPU.
REM Output: results\runs.jsonl (runs tagged peak04_rerun / peak08) and results\run_peak08_log.txt
setlocal
call C:\glucose_venv\Scripts\activate.bat
cd /d "%~dp0"
set LOG=%~dp0..\results\run_peak08_log.txt
echo ==== start %date% %time% >> "%LOG%"
echo [1/5] Preprocessing with 0.8 s peak spacing
set GLU_PEAK_DIST_S=0.8
set GLU_PROC_SUBDIR=processed_peak08
python 02_preprocess.py --workers 6 >> "%LOG%" 2>&1 || goto :err
python -c "import pandas as pd; d='C:/glucose_data/'; m=pd.read_csv(d+'processed/readings.csv')[['rid','subjectid']].merge(pd.read_csv(d+'processed/folds_subject_k5_s42.csv'),on='rid'); f=m.groupby('subjectid').fold.first(); r=pd.read_csv(d+'processed_peak08/readings.csv'); r['fold']=r.subjectid.map(f); print('readings',len(r),'without fold',int(r.fold.isna().sum())); r.dropna(subset=['fold'])[['rid','fold']].astype(int).to_csv(d+'processed_peak08/folds_subject_k5_s42.csv',index=False)" >> "%LOG%" 2>&1 || goto :err
echo [2/5] ResNet34-1D, random segment split, 0.8 s
python 03_train_eval.py --model resnet34 --input beat --split leaky --tag peak08 >> "%LOG%" 2>&1 || goto :err
echo [3/5] ResNet34-1D, person-level split, 0.8 s
python 03_train_eval.py --model resnet34 --input beat --split subject --tag peak08 >> "%LOG%" 2>&1 || goto :err
echo [4/5] ResNet34-1D, random segment split, 0.4 s (rerun on this machine for a direct comparison)
set GLU_PEAK_DIST_S=0.4
set GLU_PROC_SUBDIR=processed
python 03_train_eval.py --model resnet34 --input beat --split leaky --tag peak04_rerun >> "%LOG%" 2>&1 || goto :err
echo [5/5] ResNet34-1D, person-level split, 0.4 s
python 03_train_eval.py --model resnet34 --input beat --split subject --tag peak04_rerun >> "%LOG%" 2>&1 || goto :err
echo ==== done %date% %time% >> "%LOG%"
echo DONE. Send results\runs.jsonl and results\run_peak08_log.txt
pause
exit /b 0
:err
echo FAILED - see results\run_peak08_log.txt
pause
exit /b 1
