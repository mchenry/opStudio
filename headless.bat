@echo off
rem Headless opStudio: no browser page. Loads the model named in opstudio.ini and
rem serves the OpenAI-compatible API at http://127.0.0.1:8081/v1 (this computer
rem only) until you press Ctrl+C or run stop-opStudio.bat. The first run creates
rem opstudio.ini for you to fill in. Extra arguments go to opStudio, e.g.
rem headless.bat --config other.ini
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python -m opstudio --headless %*
echo.
pause
