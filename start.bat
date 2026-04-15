@echo off
REM ========================================================
REM  Neural Ad Impact Scorer — Windows startup script
REM ========================================================

SET ROOT=%~dp0

echo.
echo  [1/2] Starting FastAPI backend on http://localhost:8000
echo.
start "NAS Backend" cmd /k "cd /d %ROOT%backend && ..\venv\Scripts\activate && uvicorn main:app --host 0.0.0.0 --port 8000 --reload"

timeout /t 3 >nul

echo  [2/2] Starting React frontend on http://localhost:5173
echo.
start "NAS Frontend" cmd /k "cd /d %ROOT%frontend && npm run dev"

echo.
echo  Both servers are starting. Open http://localhost:5173 in your browser.
echo.
pause
