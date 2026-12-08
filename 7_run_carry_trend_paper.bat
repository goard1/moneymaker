@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [오류] 아직 초기 세팅이 완료되지 않았습니다.
    echo 먼저 1_setup.bat 를 더블클릭해 실행해 주세요.
    echo.
    pause
    exit /b 1
)

echo ========================================================
echo   캐리 + 추세 혼합 봇 - 페이퍼 트레이딩 (API 키 불필요)
echo   - 매일 00:05 UTC (한국 09:05) 일봉 종가로 리밸런싱
echo   - 상태 저장: data\carry_trend_paper.json
echo   - 중지 방법: 이 창에서 Ctrl + C
echo ========================================================
echo.

set "LEV=3"
set /p "LEV=레버리지 1/2/3 [Enter=3]: "

".venv\Scripts\python.exe" -m src.carry_trend.runner paper --capital 10000 --leverage %LEV% --loop

echo.
echo [안내] 페이퍼 트레이딩이 종료되었습니다.
pause
