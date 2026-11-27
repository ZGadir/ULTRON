@echo off
rem Switch to the script folder and check for the virtual environment.
rem This lets the launcher find the project and its dependencies from any working directory.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run setup.cmd first.
 exit /b 1
)
rem Start the desktop app with the virtual environment's Python.
rem This uses the interpreter where setup installed the chat and voice dependencies.
".venv\Scripts\python.exe" main.py
