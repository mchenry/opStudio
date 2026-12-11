@echo off
rem opStudio setup for Windows: creates .venv, installs packages, downloads llama.cpp.
rem Extra arguments go to the llama.cpp downloader (e.g. --force to update, --cpu).
setlocal
cd /d "%~dp0"

set "CHECK=import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"

rem Pick a Python 3.10+ (3.12 / 3.11 preferred), via the py launcher or PATH.
set "PY="
for %%V in (3.12 3.11 3.13 3.10 3.14) do (
    if not defined PY (
        py -%%V -c "%CHECK%" >nul 2>nul && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "%CHECK%" >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo.
    echo opStudio needs Python 3.10 or newer, and none was found.
    echo Installed Pythons:
    py -0p 2>nul
    python --version 2>nul
    echo.
    echo Install Python 3.12 from https://www.python.org/downloads/windows/
    echo and tick "Add python.exe to PATH", then run this again.
    exit /b 1
)
for /f "delims=" %%I in ('%PY% -c "import sys; print(sys.version.split()[0])"') do set "PYVER=%%I"
echo Using Python %PYVER% (%PY%)

rem Rebuild a .venv left over from an older Python.
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python -c "%CHECK%" >nul 2>nul || (
        echo Existing .venv uses Python older than 3.10 - recreating it...
        rmdir /s /q .venv
    )
)
if not exist .venv\Scripts\python.exe (
    echo Creating virtual environment...
    %PY% -m venv .venv || exit /b 1
)
.venv\Scripts\python -m pip install --upgrade pip || exit /b 1
.venv\Scripts\python -m pip install -r requirements.txt || exit /b 1
.venv\Scripts\python -m opstudio.fetch_llama %* || exit /b 1

echo.
echo Setup complete. Run opStudio.bat (or start.bat) to launch opStudio.
