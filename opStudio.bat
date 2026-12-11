@echo off
rem One-click opStudio: runs setup the first time (or if anything is missing),
rem then starts the app. Extra arguments go to opStudio, e.g. opStudio.bat --port 7861
setlocal
cd /d "%~dp0"

set "NEEDS_SETUP="
if not exist .venv\Scripts\python.exe set "NEEDS_SETUP=1"
if not exist bin\llama.cpp\VERSION set "NEEDS_SETUP=1"

if defined NEEDS_SETUP (
    echo First run: setting up opStudio. This downloads about 1 GB and takes a few minutes.
    echo.
    call setup.bat
    if errorlevel 1 (
        echo.
        echo Setup failed - see the messages above.
        pause
        exit /b 1
    )
    echo.
)

call start.bat %*
if errorlevel 1 pause
