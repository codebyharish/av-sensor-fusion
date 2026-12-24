@echo off
rem Double-click this file to open the dashboard. Close the window to stop it.
title Blind Spot dashboard
cd /d "%~dp0"
set "URL=http://localhost:8501"
rem 127.0.0.1 answers at once; the name localhost can take 2 seconds on Windows.
set "CHECK=http://127.0.0.1:8501/_stcore/health"
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"

if not exist ".venv\Scripts\python.exe" (
    echo The .venv folder is missing. Follow the Setup steps in README.md first.
    pause
    exit /b 1
)

rem Already running? Then just open the page.
"%PS%" -NoProfile -Command "try { Invoke-WebRequest %CHECK% -UseBasicParsing -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if not errorlevel 1 (
    start "" "%URL%"
    exit /b 0
)

echo Starting the dashboard. Your browser will open by itself.
echo Keep this window open while you use it. Close it to stop.
echo.

rem In the background: wait until the server answers, then open the browser.
start "" /b "%PS%" -NoProfile -Command "for ($i = 0; $i -lt 60; $i++) { try { Invoke-WebRequest %CHECK% -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process %URL%; break } catch { Start-Sleep 1 } }"

".venv\Scripts\python.exe" -m streamlit run src/dashboard/app.py --server.headless true --server.port 8501
echo.
echo The dashboard has stopped.
pause
