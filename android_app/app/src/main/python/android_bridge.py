"""Python bridge called by Android Java (Chaquopy) to run Moneymaker 24/7."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import socket
import threading
import time
from http.server import ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_lock = threading.Lock()
_app_root: Path | None = None
_chart_server: ThreadingHTTPServer | None = None
_bot_thread: threading.Thread | None = None
_bot_stop_event = threading.Event()
_bot_running = False
_last_error = ""
_active_port = 8765


def _get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except Exception:
        return "127.0.0.1"


def init_workspace(files_dir: str) -> str:
    """Initialize writable app workspace & start embedded chart/mobile HTTP server."""
    global _app_root, _chart_server
    with _lock:
        root = Path(files_dir) / "moneymaker_data"
        root.mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(parents=True, exist_ok=True)
        _app_root = root

        # Set SSL CA bundle via certifi for Android httpx/websockets
        try:
            import certifi

            ca_path = certifi.where()
            if ca_path and Path(ca_path).exists():
                os.environ["SSL_CERT_FILE"] = ca_path
                os.environ["REQUESTS_CA_BUNDLE"] = ca_path
        except Exception:
            pass

        # Copy bundled config/, web/, .env.example into writable storage
        bundled = Path(__file__).resolve().parent / "bundled_assets"
        for rel in ("config", "web"):
            src = bundled / rel
            dst = root / rel
            if src.exists():
                dst.mkdir(parents=True, exist_ok=True)
                for item in src.rglob("*"):
                    if item.is_file():
                        target = dst / item.relative_to(src)
                        # Always refresh web/ HTML assets; preserve user-edited config/ if already present
                        if rel == "web" or not target.exists():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(item, target)

        env_example = bundled / ".env.example"
        env_path = root / ".env"
        if not env_path.exists():
            if env_example.exists():
                shutil.copy2(env_example, env_path)
            else:
                env_path.write_text(
                    "BYBIT_API_KEY=\nBYBIT_API_SECRET=\nBYBIT_TESTNET=true\n"
                    "BYBIT_BASE_URL=https://api-demo.bybit.com\n"
                    "MONEYMAKER_AI_MODE=local\nMONEYMAKER_COMPOUND_MODE=ratchet\n",
                    encoding="utf-8",
                )

        os.chdir(root)
        load_dotenv(env_path, override=True)

        # Configure rotating file logger -> logs/bot.log
        log_file = root / "logs" / "bot.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=2, encoding="utf-8"),
            ],
            force=True,
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)

        # Start chart + mobile monitor HTTP server once
        if _chart_server is None:
            from src.execution.chart_server import make_handler

            html_path = root / "web" / "diagonal_trendline_chart.html"
            try:
                srv = ThreadingHTTPServer((os.getenv("MONEYMAKER_CHART_HOST", "").strip() or "0.0.0.0", _active_port), make_handler(root, html_path))
                t = threading.Thread(target=srv.serve_forever, name="ChartServer", daemon=True)
                t.start()
                _chart_server = srv
            except OSError:
                pass

    return get_status_json()


def _upsert_env(updates: dict[str, str]) -> None:
    if _app_root is None:
        return
    env_path = _app_root / ".env"
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    rem = dict(updates)
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#") or "=" not in ln:
            out.append(ln)
            continue
        k = ln.split("=", 1)[0].strip()
        if k in rem:
            out.append(f"{k}={rem.pop(k)}")
        else:
            out.append(ln)
    for k, v in rem.items():
        out.append(f"{k}={v}")
    env_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    for k, v in updates.items():
        os.environ[k] = v


def get_settings_json() -> str:
    if _app_root is not None:
        load_dotenv(_app_root / ".env", override=True)
    return json.dumps(
        {
            "bybit_api_key": os.getenv("BYBIT_API_KEY", ""),
            "bybit_api_secret": os.getenv("BYBIT_API_SECRET", ""),
            "network": os.getenv("MONEYMAKER_NETWORK", "demo"),
            "preset": os.getenv("MONEYMAKER_PRESET", "preset1"),
            "compound_mode": os.getenv("MONEYMAKER_COMPOUND_MODE", "ratchet"),
            "ai_mode": os.getenv("MONEYMAKER_AI_MODE", "local"),
            "gemini_api_key": os.getenv("GEMINI_API_KEY", ""),
            "auto_sweep_transfer": os.getenv("BYBIT_AUTO_SWEEP_TRANSFER", "false"),
        },
        ensure_ascii=False,
    )


def save_settings(
    bybit_api_key: str,
    bybit_api_secret: str,
    network: str,
    preset: str,
    compound_mode: str,
    ai_mode: str,
    gemini_api_key: str,
    auto_sweep_transfer: str = "false",
) -> str:
    net = (network or "demo").strip().lower()
    if net == "mainnet":
        testnet_str = "false"
        base_url = "https://api.bybit.com"
    elif net == "testnet":
        testnet_str = "true"
        base_url = "https://api-testnet.bybit.com"
    else:
        testnet_str = "true"
        base_url = "https://api-demo.bybit.com"

    xfer = (auto_sweep_transfer or "false").strip().lower()
    if xfer not in ("internal", "universal", "false"):
        xfer = "false"

    _upsert_env(
        {
            "BYBIT_API_KEY": (bybit_api_key or "").strip(),
            "BYBIT_API_SECRET": (bybit_api_secret or "").strip(),
            "BYBIT_TESTNET": testnet_str,
            "BYBIT_BASE_URL": base_url,
            "MONEYMAKER_NETWORK": net,
            "MONEYMAKER_PRESET": (preset or "preset1").strip().lower(),
            "MONEYMAKER_COMPOUND_MODE": (compound_mode or "ratchet").strip().lower(),
            "MONEYMAKER_AI_MODE": (ai_mode or "local").strip().lower(),
            "AI_PROVIDER": "gemini",
            "GEMINI_API_KEY": (gemini_api_key or "").strip(),
            "BYBIT_AUTO_SWEEP_TRANSFER": xfer,
            "BYBIT_SWEEP_TO_ACCOUNT": "FUND",
        }
    )
    return get_status_json()


def _bot_watchdog_loop() -> None:
    global _bot_running, _last_error
    from src.execution.runner import main as runner_main

    logger = logging.getLogger("android_bridge")
    while not _bot_stop_event.is_set():
        try:
            if _app_root is not None:
                os.chdir(_app_root)
                load_dotenv(_app_root / ".env", override=True)

            net = os.getenv("MONEYMAKER_NETWORK", "demo").strip().lower()
            preset = os.getenv("MONEYMAKER_PRESET", "preset1").strip().lower()
            if preset == "ai_regime_safe":
                cli_args = ["ai-regime", "--state", "logs/ai_regime_safe_paper_state.json", "--capital", "10000", "--dd-brake"]
            elif preset == "ai_regime":
                cli_args = ["ai-regime", "--state", "logs/ai_regime_paper_state.json", "--capital", "10000"]
            else:
                if preset in ("defensive", "preset2"):
                    cfg = "config/settings_sweep_defensive.yaml"
                elif preset == "preset3":
                    cfg = "config/settings_sweep_active.yaml"
                else:
                    cfg = "config/settings_sweep_aggressive.yaml"
                if net == "paper":
                    cli_args = ["paper", "--config", cfg, "--state", "paper_state.json"]
                else:
                    cli_args = ["live", "--config", cfg, "--confirm-live"]
                    if net == "mainnet":
                        cli_args.append("--mainnet")

            logger.info("[ANDROID] Starting Moneymaker bot: %s", " ".join(cli_args))
            _last_error = ""
            rc = runner_main(cli_args)
            if _bot_stop_event.is_set():
                break
            _last_error = f"Bot exited (code={rc}); restarting in 10s..."
            logger.warning("[ANDROID] %s", _last_error)
        except Exception as exc:
            _last_error = str(exc)
            logger.exception("[ANDROID] Bot crashed; restarting in 10s: %s", exc)

        # Wait 10s (interruptible by stop_bot)
        for _ in range(20):
            if _bot_stop_event.is_set():
                break
            time.sleep(0.5)

    _bot_running = False
    logger.info("[ANDROID] Bot watchdog stopped.")


def start_bot() -> str:
    global _bot_thread, _bot_running, _last_error
    with _lock:
        if _bot_running and _bot_thread is not None and _bot_thread.is_alive():
            return get_status_json()
        _bot_stop_event.clear()
        _bot_running = True
        _last_error = ""
        _bot_thread = threading.Thread(target=_bot_watchdog_loop, name="MoneymakerBot", daemon=True)
        _bot_thread.start()
    return get_status_json()


def stop_bot() -> str:
    global _bot_running
    with _lock:
        _bot_stop_event.set()
        _bot_running = False
    return get_status_json()


def get_status_json() -> str:
    ip = _get_local_ip()
    last_log = ""
    if _app_root is not None:
        lf = _app_root / "logs" / "bot.log"
        if lf.exists():
            try:
                lines = [ln for ln in lf.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                if lines:
                    last_log = lines[-1][-160:]
            except Exception:
                pass
    return json.dumps(
        {
            "running": bool(_bot_running and _bot_thread is not None and _bot_thread.is_alive()),
            "ip": ip,
            "port": _active_port,
            "url_pc": f"http://{ip}:{_active_port}",
            "url_mobile": f"http://{ip}:{_active_port}/mobile",
            "last_error": _last_error,
            "last_log": last_log,
        },
        ensure_ascii=False,
    )
