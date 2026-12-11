@echo off
REM SmartSignal: runs the tests and a quick evaluation, writes everything to check_output.txt
cd /d "%~dp0"
set "LOG=%~dp0check_output.txt"
echo === SmartSignal checks %date% %time% === > "%LOG%"
set "ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3") do if not defined ACT if exist "%%~P\Scripts\activate.bat" set "ACT=%%~P\Scripts\activate.bat"
if defined ACT (call "%ACT%" servellm) else (call conda activate servellm)
python -m pip install -q -r requirements.txt >> "%LOG%" 2>&1
echo === TESTS === >> "%LOG%"
python -m pytest -q >> "%LOG%" 2>&1
echo === EVALUATION (3x3, 2 seeds, quick) === >> "%LOG%"
python -m smartsignal.evaluate --nb-model models\smartsignal_nb.npz --grids 3x3 --seeds 2 --out results\quick_check >> "%LOG%" 2>&1
echo === DONE === >> "%LOG%"
echo Done. Results are in check_output.txt
