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

echo [1/3] PyInstaller / certifi 설치 확인 중...
"%PY_EXE%" -m pip install -q --upgrade pyinstaller certifi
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
    --paths "." ^
    --collect-submodules "src" ^
    --collect-data "certifi" ^
    --add-data "web;web" ^
    --add-data "config;config" ^
    --add-data ".env.example;." ^
    --hidden-import "optuna" ^
    --hidden-import "dotenv" ^
    --hidden-import "yaml" ^
    --hidden-import "httpx" ^
    --hidden-import "httpcore" ^
    --hidden-import "anyio" ^
    --hidden-import "anyio._backends._asyncio" ^
    --hidden-import "h11" ^
    --hidden-import "sniffio" ^
    --hidden-import "idna" ^
    --hidden-import "charset_normalizer" ^
    --hidden-import "certifi" ^
    --hidden-import "websockets" ^
    --hidden-import "pydantic" ^
    --hidden-import "pydantic_core" ^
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
echo   완료! 이제 Moneymaker.exe 하나만 다른 폴더로 복사해서
echo   더블클릭해도 config / web / .env 가 자동 생성되며,
echo   초기 설정 마법사(API 키 · 무료 AI · 데모/테스트넷/메인넷)가
echo   안내해 드립니다!
echo ========================================================
echo.
pause
