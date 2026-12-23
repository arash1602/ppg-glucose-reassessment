@echo off
REM Hardware-in-the-loop test on held-out patients, then energy per estimate.
REM Usage: hil_heldout.bat COM5   (ESP32-S3 on its "USB" port; close any serial monitor first)
REM   1. retrains the device model without the test patients and writes the test vectors (25_device_heldout.py)
REM   2. builds and flashes the firmware (close the serial monitor with Ctrl+C when it opens)
REM   3. streams the 30 held-out recordings -> results\esp32_hil_heldout.csv
REM   4. energy: follow the prompts with a USB power meter -> results\energy.csv
REM   5. puts the deployed model back (25_device_heldout.py --restore)
setlocal
set PORT=%1
if "%PORT%"=="" set PORT=COM3
call C:\glucose_venv\Scripts\activate.bat
cd /d "%~dp0"
python -m pip install --quiet pyserial
python ..\25_device_heldout.py || goto :err
call flash_esp32.bat
python stream_test.py --port %PORT% --avg --out esp32_hil_heldout.csv || goto :err
python energy_bench.py --port %PORT% --baud 921600 --volts 5.0 --where "USB 5 V"
python ..\25_device_heldout.py --restore
echo DONE. Send results\esp32_hil_heldout.csv, results\device_heldout_python.csv and results\energy.csv
pause
exit /b 0
:err
echo FAILED - see the error text above.
python ..\25_device_heldout.py --restore
pause
exit /b 1
