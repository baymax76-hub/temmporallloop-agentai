@echo off
cd /d "%~dp0"
start "LearnMate Backend (8001)" cmd /k "cd /d "%~dp0backend" && python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8001"
timeout /t 2 /nobreak >nul
start "LearnMate Frontend (5174)" cmd /k "cd /d "%~dp0frontend" && npm run dev -- --host 127.0.0.1 --port 5174"
timeout /t 3 /nobreak >nul
start http://127.0.0.1:5174
