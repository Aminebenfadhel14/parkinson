@echo off
title Parkinson's AI Project - Stop Containers
echo ========================================================
echo   Stopping Parkinson's AI Platform Containers...
echo ========================================================

docker compose down

echo.
echo [OK] All Parkinson containers have stopped cleanly.
timeout /t 2 /nobreak >nul
