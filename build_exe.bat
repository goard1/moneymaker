@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ========================================================
echo   Moneymaker.exe 단일 실행파일 빌드 (PyInstaller)
echo ========================================================
echo.

if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)

echo [1/3] PyInstaller 설치 확인 중...
"%PY_EXE%" -m pip install -q --upgrade pyinstaller
if errorlevel 1 (
    echo [오류] PyInstaller 설치에 실패했습니다.
    pause
    exit /b 1
)

echo [2/3] Moneymaker.exe 빌드 중... (약 30~60초 소요)
"%PY_EXE%" -m PyInstaller ^
    --noconfirm ^
    --clean ^
    --onefile ^
    --console ^
    --name "Moneymaker" ^
    --add-data "web;web" ^
    --add-data "config;config" ^
    --add-data ".env.example;." ^
    --hidden-import "optuna" ^
    --hidden-import "dotenv" ^
    --hidden-import "yaml" ^
    --hidden-import "httpx" ^
    --hidden-import "websockets" ^
    --hidden-import "pydantic" ^
    --hidden-import "numpy" ^
    --hidden-import "pandas" ^
    src/launcher.py

if errorlevel 1 (
    echo [오류] EXE 빌드에 실패했습니다.
    pause
    exit /b 1
)

echo [3/3] Moneymaker.exe 를 프로젝트 루트로 복사 중...
copy /Y "dist\Moneymaker.exe" "Moneymaker.exe" >nul

echo.
echo ========================================================
echo   완료! 이제 Moneymaker.exe 만 더블클릭하면
echo   차트 서버 + 그록데스크 + 모바일 모니터 + 자동매매 봇이
echo   한 번에 실행됩니다!
echo ========================================================
echo.
pause
