@echo off
REM Reruns every CPU script behind a published table (feature models, baselines, personalisation,
REM subgroups and detection, leave-one-group-out, MUST, foundation-model probes), then the revision
REM analyses on top of them, so that all numbers come from one run of the released code.
REM Writes results_repro\ (a fresh copy of results; the published results are not changed). About 2-3 h.
REM Device-model scripts 12-14 are not rerun: they overwrite C:\glucose_data\models and the firmware header.
setlocal
call C:\glucose_venv\Scripts\activate.bat
cd /d "%~dp0code"
set R=%~dp0results_repro
if not exist "%R%" robocopy "%~dp0results" "%R%" /E /XD figures _windows_run_backup /NFL /NDL /NJH /NJS > nul
set GLU_RESULTS_DIR=%R%
set PYTHONPATH=%~dp0code
set LOG=%R%\reproduce_log.txt
echo ==== start %date% %time% > "%LOG%"
copy /y "%~dp0results\runs.jsonl" "%R%\runs.jsonl" > nul
echo [published] 04_baselines & echo ==== 04_baselines >> "%LOG%" & python 04_baselines.py >> "%LOG%" 2>&1 || goto :err
set PR=%R%\preds
echo [published] 05_personalize & echo ==== 05_personalize >> "%LOG%" & python 05_personalize.py "%PR%\baseline_demo_subject.csv" "%PR%\baseline_mean_subject.csv" "%PR%\baseline_ppg_demo_gbm_subject.csv" "%PR%\baseline_ppg_gbm_subject.csv" "%PR%\baseline_preop_carry_subject.csv" "%PR%\resnet34_beat_subject.csv" "%PR%\resnet34_beat_subject_demo.csv" "%PR%\resnet34_seg10_subject.csv" "%PR%\tiny_beat_subject.csv" >> "%LOG%" 2>&1 || goto :err
for %%S in (07_report 10_multisignal_eval 11_must_external_features 16_causal_ablation 18_robustness_factorial 20_subgroups_detection) do (echo [published] %%S & echo ==== %%S >> "%LOG%" & python %%S.py >> "%LOG%" 2>&1 || goto :err)
echo [published] 21_foundation_models probe & echo ==== 21 probe >> "%LOG%" & python 21_foundation_models.py probe >> "%LOG%" 2>&1 || goto :err
for %%S in (19_must_matched 27_cohort 28_statistics_revision 29_patient_level_detection 24_peak_spacing 26_label_checks) do (echo [revision] %%S & echo ==== %%S >> "%LOG%" & python %%S.py >> "%LOG%" 2>&1 || goto :err)
echo [revision] 23_timing_robustness & echo ==== 23 >> "%LOG%" & python 23_timing_robustness.py --workers 4 >> "%LOG%" 2>&1 || goto :err
echo ALL DONE %date% %time% >> "%LOG%"
echo ALL DONE %date% %time% > "%R%\reproduce_done.txt"
echo ALL DONE
pause
exit /b 0
:err
echo FAILED - see %LOG%
echo FAILED %date% %time% >> "%LOG%"
pause
exit /b 1
