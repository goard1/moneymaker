@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist "web\diagonal_trendline_chart.html" (
    echo [오류] web\diagonal_trendline_chart.html 파일을 찾을 수 없습니다.
    pause
    exit /b 1
)

echo 실시간 차트 및 자동 빗각 뷰어를 기본 브라우저로 엽니다...
start "" "%~dp0web\diagonal_trendline_chart.html"
