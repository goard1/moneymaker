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

if not exist ".env" (
    copy /Y ".env.example" ".env" >nul
)

findstr /C:"your_bybit_api_key" ".env" >nul 2>&1
if %errorlevel%==0 (
    echo [안내] .env 파일에 바이빗 가상거래 API 키가 아직 입력되지 않았습니다.
    echo 메모장으로 .env 파일을 열어 드립니다.
    echo BYBIT_API_KEY 와 BYBIT_API_SECRET 를 입력하고 저장한 뒤 다시 실행해 주세요.
    echo.
    start notepad.exe ".env"
    pause
    exit /b 1
)

echo ========================================================
echo   Moneymaker 바이빗 공식 가상거래 연동 (실계좌 차단 안전모드)
echo   - --mainnet 미사용: 실전 계좌로는 절대 주문되지 않습니다
echo ========================================================
echo.

echo [1] 가상거래 서버 선택:
echo   1. Bybit Demo Trading - api-demo.bybit.com [권장, 기본값]
echo   2. Bybit Testnet      - api-testnet.bybit.com
set "ENV_CHOICE=1"
set /p "ENV_CHOICE=번호 입력 [Enter=1]: "

if "%ENV_CHOICE%"=="2" (
    set "BYBIT_TESTNET=true"
    set "BYBIT_BASE_URL=https://api-testnet.bybit.com"
) else (
    set "BYBIT_TESTNET=true"
    set "BYBIT_BASE_URL=https://api-demo.bybit.com"
)

echo.
echo [2] 프리셋 선택:
echo   1. Profit Sweep 공격형 - BTC 50%% + XRP 50%% [권장, 기본값]
echo   2. Sweet Spot 안정형 - 5분봉 저배율
echo   3. Profit Sweep 적극 진입형 - RSI 46/54 · ATR 0.0 (고회전)
set "PRESET_CHOICE=1"
set /p "PRESET_CHOICE=번호 입력 [Enter=1]: "

set "CONFIG_PATH=config/settings_sweep_aggressive.yaml"
if "%PRESET_CHOICE%"=="2" set "CONFIG_PATH=config/settings_5m_active.yaml"
if "%PRESET_CHOICE%"=="3" set "CONFIG_PATH=config/settings_sweep_active.yaml"

echo.
echo ========================================================
echo   연결 서버: %BYBIT_BASE_URL%
echo   설정 파일: %CONFIG_PATH%
echo   중지 방법: 이 창에서 Ctrl + C
echo ========================================================
echo.

".venv\Scripts\python.exe" -m src.execution.runner live --config "%CONFIG_PATH%" --confirm-live

echo.
echo [안내] 바이빗 가상거래 봇이 종료되었습니다.
pause
