@echo off
rem Launch opStudio. Extra arguments are passed through (e.g. --port 7861).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Run setup.bat first.
    exit /b 1
)
.venv\Scripts\python -m opstudio %*
