@echo off
setlocal
title Parkinson - HTML Workspace and Model API
cd /d "%~dp0"
set "PROJECT_PYTHON=%~dp0venv\Scripts\python.exe"
if not exist "%PROJECT_PYTHON%" (
    echo [ERROR] Missing project environment: venv\Scripts\python.exe
    echo Create it and install requirements.txt before starting.
    pause
    exit /b 1
)
echo Parkinson: http://localhost:8085/dashboard.html
echo The HTML interface and prediction API run on the same server.
echo Keep this window open. Press Ctrl+C to stop the application.
"%PROJECT_PYTHON%" "%~dp0run_frontend.py" --open-browser
if errorlevel 1 pause
endlocal
