@echo off
cd /d "%~dp0"
set "HF_HOME=%~dp0..\cache\huggingface"
set "PIP_CACHE_DIR=%~dp0..\cache\pip"
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" setup_voice.py
if errorlevel 1 goto fail
echo Setup complete. Run run.cmd next.
exit /b 0
:fail
echo Setup failed. Check the error above.
exit /b 1
