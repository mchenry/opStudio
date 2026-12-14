@echo off
rem Stops opStudio and anything it left running, without a reboot:
rem   1. opStudio itself: any python/pythonw started as "-m opstudio" (even when
rem      Task Manager doesn't show it by that name), plus everything it started.
rem   2. Leftover engines: llama-server.exe / sd-server.exe, but only ones running
rem      from opStudio's bin\llama.cpp or bin\sd.cpp folders.
rem   3. Then reports anything still listening on opStudio's ports (7860 UI,
rem      8081 chat engine, 8082 headless images API, 8091 image engine). Those
rem      are only reported, never ended: port 7860 is also Gradio's default, so
rem      it may be another app.
setlocal
cd /d "%~dp0"
echo Stopping opStudio...
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command "$n = 0; Get-CimInstance Win32_Process | Where-Object { ($_.Name -like 'python*' -and $_.CommandLine -match '-m\s+opstudio\b') -or ($_.Name -in 'llama-server.exe','sd-server.exe' -and $_.ExecutablePath -match '\\bin\\(llama\.cpp|sd\.cpp)\\') } | ForEach-Object { $n++; Write-Host ('  ending ' + $_.Name + ' (process ' + $_.ProcessId + ')'); taskkill /f /t /pid $_.ProcessId 2>&1 | Out-Null }; if ($n -eq 0) { Write-Host '  nothing of opStudio''s was running' }"

if exist "logs\running.json" del /q "logs\running.json" >nul 2>&1

rem Give Windows a moment to release the ports, then check them.
timeout /t 2 /nobreak >nul
set "BUSY="
for %%P in (7860 8081 8082 8091) do (
  for /f "tokens=5" %%A in ('netstat -ano -p TCP ^| findstr /r /c:":%%P  *[^ ]*  *LISTENING"') do (
    set "BUSY=1"
    for /f "tokens=1 delims=," %%N in ('tasklist /fi "PID eq %%A" /fo csv /nh') do (
      echo   port %%P is still in use by %%~N ^(process %%A^): left alone, end it yourself if it's opStudio's
    )
  )
)

echo.
if defined BUSY (
  echo Done, but something is still using an opStudio port: see above.
  echo To end it:  taskkill /f /t /pid NUMBER
) else (
  echo Done. opStudio's ports are free: you can start opStudio, git pull, or delete the folder.
)
echo.
pause
