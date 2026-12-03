@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [오류] .venv가 없습니다. 먼저 1_setup.bat 을 실행하세요.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m src.backtest.live_report --history live_trades_history.jsonl
echo.
pause
