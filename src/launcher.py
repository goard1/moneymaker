"""All-in-one Moneymaker Launcher (Chart Server + Grok Desk + Mobile + Trading Bot).

Can be run directly via `python -m src.launcher` or packaged into a single
Windows executable (`Moneymaker.exe`) using `build_exe.bat` (PyInstaller).
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import socket
import sys
import threading
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv

from src.execution.chart_server import make_handler
from src.execution.runner import main as runner_main


def resolve_app_root() -> Path:
    """Return writable workspace root (next to Moneymaker.exe when frozen)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resolve_resource_root() -> Path:
    """Return read-only bundled resource root (_MEIPASS when frozen)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return resolve_app_root()


def _ensure_runtime_files(app_root: Path, res_root: Path) -> None:
    """Copy default config/ and .env.example next to exe if missing."""
    for rel in ("config", "web"):
        dst = app_root / rel
        src = res_root / rel
        if not dst.exists() and src.exists():
            shutil.copytree(src, dst)

    env_path = app_root / ".env"
    env_example = app_root / ".env.example"
    if not env_example.exists() and (res_root / ".env.example").exists():
        shutil.copy2(res_root / ".env.example", env_example)
    if not env_path.exists() and env_example.exists():
        shutil.copy2(env_example, env_path)


def _get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except Exception:
        return "127.0.0.1"


def start_chart_server_thread(
    app_root: Path,
    res_root: Path,
    host: str = "0.0.0.0",
    port: int = 8765,
) -> ThreadingHTTPServer | None:
    """Start Supercharts + Grok Desk + Mobile Monitor HTTP server in background."""
    html_path = app_root / "web" / "diagonal_trendline_chart.html"
    if not html_path.exists():
        html_path = res_root / "web" / "diagonal_trendline_chart.html"

    try:
        server = ThreadingHTTPServer((host, port), make_handler(app_root, html_path))
    except OSError:
        print(f"[차트 서버] 이미 http://127.0.0.1:{port} 에서 실행 중입니다.")
        return None

    thread = threading.Thread(target=server.serve_forever, name="ChartServer", daemon=True)
    thread.start()
    local_ip = _get_local_ip()
    print(f"[차트 서버] PC 차트 & 그록데스크 : http://127.0.0.1:{port}")
    print(f"[모바일   ] 폰 실시간 모니터     : http://{local_ip}:{port}/mobile")
    return server


def main() -> int:
    app_root = resolve_app_root()
    res_root = resolve_resource_root()
    os.chdir(app_root)
    _ensure_runtime_files(app_root, res_root)
    load_dotenv(app_root / ".env")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    print("========================================================")
    print("  🚀 MONEYMAKER ALL-IN-ONE LAUNCHER")
    print("  - Supercharts + Grok Desk + Mobile + Trading Bot 통합")
    print("========================================================")
    print()

    server = start_chart_server_thread(app_root, res_root, host="0.0.0.0", port=8765)
    try:
        webbrowser.open("http://127.0.0.1:8765")
    except Exception:
        pass

    print()
    print("[1] 실행 모드 선택:")
    print("  1. Bybit Demo Trading (api-demo.bybit.com) [권장, 기본값]")
    print("  2. Bybit Testnet      (api-testnet.bybit.com)")
    print("  3. 로컬 페이퍼 트레이딩 (API 키 불필요)")
    print("  4. 차트 + 그록데스크만 실행 (봇 꺼둠)")
    mode = input("번호 입력 [Enter=1]: ").strip() or "1"

    if mode == "4":
        print("\n차트 서버만 실행 중입니다. 종료하려면 Ctrl + C 를 누르세요.")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            if server is not None:
                server.shutdown()
        return 0

    print()
    print("[2] 전략 프리셋 선택:")
    print("  1. Profit Sweep 공격형      - RSI 38/62 · ATR 0.60 [안정 밸런스]")
    print("  2. Sweet Spot 안정형        - 5분봉 저배율")
    print("  3. Profit Sweep 적극 진입형 - RSI 46/54 · ATR 0.00 [고회전, 권장]")
    preset = input("번호 입력 [Enter=3]: ").strip() or "3"

    cfg_map = {
        "1": "config/settings_sweep_aggressive.yaml",
        "2": "config/settings_5m_active.yaml",
        "3": "config/settings_sweep_active.yaml",
    }
    config_path = cfg_map.get(preset, "config/settings_sweep_active.yaml")

    print()
    print("========================================================")
    print(f"  설정 파일 : {config_path}")
    print("  중지 방법 : Ctrl + C")
    print("========================================================")
    print()

    try:
        if mode == "3":
            return runner_main([
                "paper",
                "--config",
                config_path,
                "--state",
                "paper_state.json",
            ])

        os.environ["BYBIT_TESTNET"] = "true"
        if mode == "2":
            os.environ["BYBIT_BASE_URL"] = "https://api-testnet.bybit.com"
        else:
            os.environ["BYBIT_BASE_URL"] = "https://api-demo.bybit.com"

        api_key = os.getenv("BYBIT_API_KEY", "").strip()
        if not api_key or "your_bybit_api_key" in api_key.lower():
            print("[안내] .env 파일에 BYBIT_API_KEY / BYBIT_API_SECRET 을 먼저 입력해 주세요.")
            if sys.platform == "win32":
                os.startfile(str(app_root / ".env"))  # type: ignore[attr-defined]
            input("입력 후 Enter를 눌러 종료하고 다시 실행하세요...")
            return 1

        return runner_main([
            "live",
            "--config",
            config_path,
            "--confirm-live",
        ])
    except KeyboardInterrupt:
        print("\n[안내] 사용자 요청으로 Moneymaker를 종료합니다.")
        return 0
    finally:
        if server is not None:
            server.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
