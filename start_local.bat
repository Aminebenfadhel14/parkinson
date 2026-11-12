@echo off
title Parkinson's AI Project - Local Launcher
echo ========================================================
echo   Starting Parkinson's AI Platform (Local Python)...
echo ========================================================

start /b python run_frontend.py
start /b streamlit run app.py --server.port 8501 --server.headless true

timeout /t 3 /nobreak >nul
start http://localhost:8085/dashboard.html
start http://localhost:8501

echo.
echo [OK] Platform is running!
echo Frontend: http://localhost:8085/dashboard.html
echo AI Backend: http://localhost:8501
