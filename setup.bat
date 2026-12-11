@echo off
rem opStudio setup for Windows: creates .venv, installs packages, downloads llama.cpp.
rem Extra arguments go to the llama.cpp downloader (e.g. --force to update, --cpu).
setlocal
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python 3.10+ was not found. Install it from python.org and tick "Add python.exe to PATH".
    exit /b 1
)

if not exist .venv\Scripts\python.exe (
    echo Creating virtual environment...
    %PY% -m venv .venv || exit /b 1
)
.venv\Scripts\python -m pip install --upgrade pip || exit /b 1
.venv\Scripts\python -m pip install -r requirements.txt || exit /b 1
.venv\Scripts\python -m opstudio.fetch_llama %* || exit /b 1

echo.
echo Setup complete. Run start.bat to launch opStudio.
