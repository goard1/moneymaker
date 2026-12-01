@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist "web\diagonal_trendline_chart.html" (
    echo [오류] web\diagonal_trendline_chart.html 파일을 찾을 수 없습니다.
    pause
    exit /b 1
)

if exist ".venv\Scripts\python.exe" (
    echo 로컬 차트 연동 서버를 시작하고 브라우저를 엽니다...
    start "Moneymaker Chart Server" /min ".venv\Scripts\python.exe" -m src.execution.chart_server --port 8765
    timeout /t 1 /nobreak >nul
    start "" "http://127.0.0.1:8765/"
) else (
    echo [안내] .venv가 없어 정적 차트 파일만 엽니다. (봇 연동은 1_setup.bat 실행 후 지원)
    start "" "%~dp0web\diagonal_trendline_chart.html"
)
