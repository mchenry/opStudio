@echo off
rem Headless opStudio in the background: like headless.bat, but with no window, so
rem nothing to keep open. It loads the models named in opstudio.ini and serves their
rem APIs (this computer only) until you run stop-opStudio.bat (or Quit on the page,
rem when [ui] page is on). An icon near the clock shows its state: right-click it for
rem the addresses, the log and Quit. A pop-up says why if it couldn't start. Its output goes to logs\headless.log. Extra arguments go to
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
echo Starting opStudio headless in the background: look for its icon near the clock
echo (maybe behind the ^^ arrow). Right-click the icon for its addresses and to quit.
echo You can close this window. Log: logs\headless.log
