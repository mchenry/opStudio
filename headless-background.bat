@echo off
rem Headless opStudio in the background: like headless.bat, but with no window, so
rem nothing to keep open. It loads the models named in opstudio.ini and serves their
rem APIs (this computer only) until you run stop-opStudio.bat (or Quit on the page,
rem when [ui] page is on). A pop-up says when it's running, and where, or why it
rem couldn't start. Its output goes to logs\headless.log. Extra arguments go to
rem opStudio, e.g. headless-background.bat --config other.ini
cd /d "%~dp0"
if not exist .venv\Scripts\pythonw.exe (
    echo Run setup.bat first.
    pause
    exit /b 1
)
if not exist opstudio.ini (
    echo opstudio.ini doesn't exist yet: run headless.bat once to create it, fill in
    echo the model to load, then start this again.
    pause
    exit /b 1
)
start "" .venv\Scripts\pythonw.exe -m opstudio --headless %*
echo Starting opStudio headless in the background: a pop-up says when it's ready.
echo You can close this window. To stop it: stop-opStudio.bat. Log: logs\headless.log
