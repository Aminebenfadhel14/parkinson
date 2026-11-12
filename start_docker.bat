@echo off
title Parkinson's AI Project - Docker Launcher
echo ========================================================
echo   Starting Parkinson's AI Platform (Docker Containers)...
echo ========================================================

docker compose up -d

echo.
echo Containers started successfully!
echo Waiting for services to initialize...
timeout /t 3 /nobreak >nul

echo Opening browser...
start http://localhost:8085/dashboard.html
start http://localhost:8501

echo.
echo [OK] Platform is running!
echo Frontend: http://localhost:8085/dashboard.html
echo AI Backend: http://localhost:8501
echo.
echo Press any key to exit this window (containers will keep running).
pause >nul
