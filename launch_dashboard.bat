@echo off
title DS-505 Fee Portal Fraud Guard
cd /d "%~dp0"
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)
start http://localhost:8501
streamlit run app/app.py --server.headless=true
pause
