@echo off
rem One-click opStudio: runs setup the first time (or if anything is missing),
rem then starts the app without a console window. Use start.bat instead to see
rem its output. Extra arguments go to opStudio, e.g. opStudio.bat --port 7861
setlocal
cd /d "%~dp0"

set "NEEDS_SETUP="
if not exist .venv\Scripts\pythonw.exe set "NEEDS_SETUP=1"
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

rem A shortcut that starts opStudio with no window at all (not even a flash).
if not exist opStudio.lnk (
    powershell -NoProfile -Command "$s = (New-Object -ComObject WScript.Shell).CreateShortcut('%CD%\opStudio.lnk'); $s.TargetPath = '%CD%\.venv\Scripts\pythonw.exe'; $s.Arguments = '-m opstudio'; $s.WorkingDirectory = '%CD%'; $s.Description = 'opStudio - run local AI models'; $s.Save()" >nul 2>nul
    if exist opStudio.lnk echo Created the opStudio shortcut - copy it to your Desktop or Start menu if you like.
)

echo Starting opStudio - it opens in your browser. Use its Quit button to stop it.
start "" .venv\Scripts\pythonw.exe -m opstudio %*
