@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ========================================================
echo   Moneymaker 초기 환경 세팅 (Windows)
echo ========================================================
echo.

set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 --version >nul 2>&1
    if %errorlevel%==0 set "PY_CMD=py -3"
)
if not defined PY_CMD (
    where python >nul 2>&1
    if %errorlevel%==0 set "PY_CMD=python"
)

if not defined PY_CMD (
    echo [오류] Python 3.11 이상이 설치되어 있지 않습니다.
    echo https://www.python.org/downloads/ 에서 설치 시 "Add python.exe to PATH"를 체크해 주세요.
    echo.
    pause
    exit /b 1
)

echo [1/4] Python 버전 확인:
%PY_CMD% --version
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [2/4] 가상환경 .venv 생성 중...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [오류] 가상환경 생성에 실패했습니다.
        pause
        exit /b 1
    )
) else (
    echo [2/4] 기존 .venv 가상환경을 사용합니다.
)
echo.

echo [3/4] 필수 패키지 설치 중...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\pip.exe" install -e ".[dev]"
if errorlevel 1 (
    echo [오류] 패키지 설치에 실패했습니다. 인터넷 연결 및 Python 버전을 확인해 주세요.
    pause
    exit /b 1
)
echo.

if not exist ".env" (
    copy /Y ".env.example" ".env" >nul
    echo [안내] .env 파일을 생성했습니다. 바이빗 공식 가상거래/AI 사용 시 .env에 API 키를 입력하세요.
) else (
    echo [안내] 기존 .env 파일이 유지됩니다.
)
echo.

echo [4/4] 테스트 실행으로 정상 설치 확인 중...
".venv\Scripts\pytest.exe" -q
if errorlevel 1 (
    echo [경고] 일부 테스트가 실패했습니다. 위 로그를 확인해 주세요.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo   세팅 완료!
echo   - API 키 없이 바로 가상투자: 2_run_paper.bat 실행
echo   - 바이빗 공식 가상거래 연동: .env 편집 후 3_run_bybit_virtual.bat 실행
echo   - 실시간 빗각 차트 보기:     4_open_chart.bat 실행
echo ========================================================
echo.
pause
