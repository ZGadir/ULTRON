@echo off
rem Set project-relative cache paths and create the Python virtual environment.
rem Setup uses these locations to keep dependencies and downloads with the project.
cd /d "%~dp0"
set "HF_HOME=%~dp0..\cache\huggingface"
set "PIP_CACHE_DIR=%~dp0..\cache\pip"
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv
if errorlevel 1 goto fail
rem Upgrade pip and install the project's Python dependencies.
rem The desktop app and voice setup both run from this virtual environment.
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
rem Run voice setup to download the speech models.
rem The microphone and voice playback features load these models at runtime.
".venv\Scripts\python.exe" setup_voice.py
if errorlevel 1 goto fail
echo Setup complete. Run run.cmd next.
exit /b 0
:fail
rem Report setup failure and return a nonzero exit status.
rem A caller can use the status to detect unsuccessful setup.
echo Setup failed. Check the error above.
exit /b 1
