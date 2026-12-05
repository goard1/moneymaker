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
echo   Moneymaker 로컬 실시간 페이퍼 트레이딩 (API 키 불필요)
echo   - Bybit 실전 실시간 WebSocket 시세 + 가상 계좌 시뮬레이션
echo   - 빗각 Soft Sizing Tilt / Profit Sweep / 상태 자동 저장 포함
echo ========================================================
echo.

echo [1] 프리셋 선택:
echo   1. Profit Sweep 공격형 - BTC 50%% + XRP 50%% [권장, 기본값]
echo   2. Sweet Spot 안정형 - 5분봉 저배율
echo   3. Profit Sweep 적극 진입형 - RSI 46/54 · ATR 0.0 (고회전)
set "PRESET_CHOICE=1"
set /p "PRESET_CHOICE=번호 입력 [Enter=1]: "

set "CONFIG_PATH=config/settings_sweep_aggressive.yaml"
if "%PRESET_CHOICE%"=="2" set "CONFIG_PATH=config/settings_5m_active.yaml"
if "%PRESET_CHOICE%"=="3" set "CONFIG_PATH=config/settings_sweep_active.yaml"

echo.
echo [2] AI Review Gate 사용 여부:
echo   1. 끄기 - 순수 룰 + 빗각 엔진만 실행 [권장, 기본값]
echo   2. 켜기 - Shadow Mode (AI 판단 로그 기록, .env에 API 키 필요)
set "AI_CHOICE=1"
set /p "AI_CHOICE=번호 입력 [Enter=1]: "

set "AI_FLAG=--no-ai"
if "%AI_CHOICE%"=="2" set "AI_FLAG="

echo.
echo ========================================================
echo   설정 파일: %CONFIG_PATH%
echo   상태 저장: paper_state.json
echo   중지 방법: 이 창에서 Ctrl + C
echo ========================================================
echo.

".venv\Scripts\python.exe" -m src.execution.runner paper --config "%CONFIG_PATH%" --state paper_state.json %AI_FLAG%

echo.
echo [안내] 페이퍼 트레이딩이 종료되었습니다.
pause
