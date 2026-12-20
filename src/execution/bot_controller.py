"""Web GUI Bot Process Controller & .env Settings Manager.

Provides a thread-safe backend for the Moneymaker Web Control Center (`/control`),
allowing users to configure Bybit API keys, AI provider keys, strategy presets,
and Profit-Sweep auto-transfer settings from the browser, and start/stop the bot
with real-time log streaming.
"""

from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

STRATEGY_PRESETS: dict[str, dict[str, str]] = {
    "aggressive": {
        "label": "공격형 (2.0배 스윕 · 1회차 AI 뉴스 게이트)",
        "config": "config/settings_sweep_aggressive.yaml",
    },
    "defensive": {
        "label": "방어형 (L2 부분 언와인드 · 1회차 AI 뉴스 게이트)",
        "config": "config/settings_sweep_defensive.yaml",
    },
    "ai_regime": {
        "label": "AI 장세 스위칭 (A+B 하이브리드 · 6대 무기 1배 페이퍼)",
        "config": "ai-regime",
    },
    "ai_regime_safe": {
        "label": "AI 장세 스위칭 (변동성+DD 브레이크 안전형 페이퍼)",
        "config": "ai-regime-safe",
    },
    "ross_1h": {
        "label": "로스 카메론 1H 안정형 (EMA200 · 1:3 · 12코인 멀티스캔)",
        "config": "ross-1h",
    },
    "ross_scanner": {
        "label": "로스 카메론 급등 스캐너 (거래량 2.5배↑ · 15m 불플래그/쌍바닥)",
        "config": "ross-scanner",
    },
}

NETWORK_URLS: dict[str, tuple[str, str]] = {
    "demo": ("true", "https://api-demo.bybit.com"),
    "testnet": ("true", "https://api-testnet.bybit.com"),
    "mainnet": ("false", "https://api.bybit.com"),
    "paper": ("true", "https://api-demo.bybit.com"),
}


def _is_real_secret(val: str | None) -> bool:
    if not val:
        return False
    v = val.strip()
    if len(v) < 8:
        return False
    low = v.lower()
    return not any(tok in low for tok in ("your_", "placeholder", "changeme", "example", "replace_me"))


def _mask_secret(val: str | None) -> str:
    if not _is_real_secret(val):
        return ""
    v = (val or "").strip()
    if len(v) <= 8:
        return v[:2] + "****"
    return f"{v[:4]}****{v[-4:]}"


def _upsert_env(env_path: Path, updates: dict[str, str]) -> None:
    lines: list[str] = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in remaining:
            new_lines.append(f"{key}={remaining.pop(key)}")
        else:
            new_lines.append(line)

    if remaining:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        for k, v in remaining.items():
            new_lines.append(f"{k}={v}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    for k, v in updates.items():
        os.environ[k] = v


class BotProcessController:
    """Manages `.env` GUI settings and the live/paper trading bot subprocess."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root).resolve()
        self.env_path = self.project_root / ".env"
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._started_at: float | None = None
        self._active_strategy: str = ""
        self._active_network: str = ""
        self._last_error: str = ""
        self._logs: collections.deque[str] = collections.deque(maxlen=250)

    def _read_env(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        if self.env_path.exists():
            for k, v in dotenv_values(self.env_path).items():
                if k and v is not None:
                    merged[k] = str(v)
        for k in (
            "BYBIT_API_KEY",
            "BYBIT_API_SECRET",
            "BYBIT_TESTNET",
            "BYBIT_BASE_URL",
            "MONEYMAKER_NETWORK",
            "MONEYMAKER_PRESET",
            "MONEYMAKER_AI_MODE",
            "AI_PROVIDER",
            "AI_MODEL",
            "GEMINI_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "BYBIT_AUTO_SWEEP_TRANSFER",
            "BYBIT_SUB_UID",
            "BYBIT_MAIN_UID",
            "BYBIT_SWEEP_TO_ACCOUNT",
        ):
            if k not in merged and os.getenv(k) is not None:
                merged[k] = str(os.getenv(k) or "")
        return merged

    def get_settings(self) -> dict[str, Any]:
        """Return current GUI settings with secrets masked (never exposes raw keys)."""
        env = self._read_env()
        network = env.get("MONEYMAKER_NETWORK", "").strip().lower()
        if network not in NETWORK_URLS:
            base_url = env.get("BYBIT_BASE_URL", "").lower()
            testnet = env.get("BYBIT_TESTNET", "true").lower()
            if "demo" in base_url:
                network = "demo"
            elif "testnet" in base_url or testnet == "true":
                network = "testnet"
            else:
                network = "mainnet"

        preset = env.get("MONEYMAKER_PRESET", "aggressive").strip().lower()
        if preset not in STRATEGY_PRESETS:
            preset = "aggressive"

        ai_mode = env.get("MONEYMAKER_AI_MODE", "").strip().lower()
        if ai_mode not in ("gemini", "openai", "claude", "local", "off"):
            ai_mode = env.get("AI_PROVIDER", "gemini").strip().lower()
            if ai_mode not in ("gemini", "openai", "claude"):
                ai_mode = "gemini"

        auto_xfer = env.get("BYBIT_AUTO_SWEEP_TRANSFER", "false").strip().lower()
        if auto_xfer in ("universal", "sub_to_main", "main", "true", "1", "yes"):
            auto_xfer = "universal"
        elif auto_xfer in ("internal", "inter", "same_uid"):
            auto_xfer = "internal"
        else:
            auto_xfer = "false"

        return {
            "network": network,
            "preset": preset,
            "ai_mode": ai_mode,
            "ai_model": env.get("AI_MODEL", "gemini-3.5-flash-lite").strip(),
            "auto_sweep_transfer": auto_xfer,
            "sub_uid": env.get("BYBIT_SUB_UID", "").strip(),
            "main_uid": env.get("BYBIT_MAIN_UID", "").strip(),
            "sweep_to_account": (env.get("BYBIT_SWEEP_TO_ACCOUNT", "FUND").strip().upper() or "FUND"),
            "cb_enabled": env.get("MONEYMAKER_CB_ENABLED", "false").strip().lower() in ("1", "true", "yes"),
            "cb_dd_pct": float(env.get("MONEYMAKER_CB_DD_PCT", "25") or 25),
            "cb_max_loss_usd": float(env.get("MONEYMAKER_CB_MAX_LOSS_USD", "0") or 0),
            "secrets": {
                "bybit_api_key_set": _is_real_secret(env.get("BYBIT_API_KEY")),
                "bybit_api_key_masked": _mask_secret(env.get("BYBIT_API_KEY")),
                "bybit_api_secret_set": _is_real_secret(env.get("BYBIT_API_SECRET")),
                "bybit_api_secret_masked": _mask_secret(env.get("BYBIT_API_SECRET")),
                "gemini_api_key_set": _is_real_secret(env.get("GEMINI_API_KEY")),
                "gemini_api_key_masked": _mask_secret(env.get("GEMINI_API_KEY")),
                "openai_api_key_set": _is_real_secret(env.get("OPENAI_API_KEY")),
                "openai_api_key_masked": _mask_secret(env.get("OPENAI_API_KEY")),
                "anthropic_api_key_set": _is_real_secret(env.get("ANTHROPIC_API_KEY")),
                "anthropic_api_key_masked": _mask_secret(env.get("ANTHROPIC_API_KEY")),
            },
            "presets": STRATEGY_PRESETS,
        }

    def save_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and persist GUI settings to `.env` (only overwrites non-empty secrets)."""
        updates: dict[str, str] = {}

        network = str(payload.get("network") or "demo").strip().lower()
        if network not in NETWORK_URLS:
            raise ValueError(f"Unsupported network: {network}")
        testnet_val, base_url = NETWORK_URLS[network]
        updates["MONEYMAKER_NETWORK"] = network
        updates["BYBIT_TESTNET"] = testnet_val
        updates["BYBIT_BASE_URL"] = base_url

        preset = str(payload.get("preset") or "aggressive").strip().lower()
        if preset not in STRATEGY_PRESETS:
            raise ValueError(f"Unsupported strategy preset: {preset}")
        updates["MONEYMAKER_PRESET"] = preset
        updates["MONEYMAKER_COMPOUND_MODE"] = "ratchet"

        ai_mode = str(payload.get("ai_mode") or "gemini").strip().lower()
        if ai_mode not in ("gemini", "openai", "claude", "local", "off"):
            raise ValueError(f"Unsupported AI mode: {ai_mode}")
        updates["MONEYMAKER_AI_MODE"] = ai_mode
        if ai_mode in ("gemini", "openai", "claude"):
            updates["AI_PROVIDER"] = ai_mode

        ai_model = str(payload.get("ai_model") or "").strip()
        if ai_model:
            updates["AI_MODEL"] = ai_model

        auto_xfer = str(payload.get("auto_sweep_transfer") or "false").strip().lower()
        if auto_xfer not in ("false", "internal", "universal"):
            auto_xfer = "false"
        updates["BYBIT_AUTO_SWEEP_TRANSFER"] = auto_xfer
        updates["BYBIT_SUB_UID"] = str(payload.get("sub_uid") or "").strip()
        updates["BYBIT_MAIN_UID"] = str(payload.get("main_uid") or "").strip()
        to_acct = str(payload.get("sweep_to_account") or "FUND").strip().upper()
        updates["BYBIT_SWEEP_TO_ACCOUNT"] = to_acct if to_acct in ("FUND", "UNIFIED") else "FUND"

        cb_enabled = bool(payload.get("cb_enabled", False))
        updates["MONEYMAKER_CB_ENABLED"] = "true" if cb_enabled else "false"
        try:
            cb_dd_pct = max(5.0, min(95.0, float(payload.get("cb_dd_pct") or 25.0)))
        except (TypeError, ValueError):
            cb_dd_pct = 25.0
        updates["MONEYMAKER_CB_DD_PCT"] = f"{cb_dd_pct:g}"
        try:
            cb_max_usd = max(0.0, float(payload.get("cb_max_loss_usd") or 0.0))
        except (TypeError, ValueError):
            cb_max_usd = 0.0
        updates["MONEYMAKER_CB_MAX_LOSS_USD"] = f"{cb_max_usd:g}"

        # Secret fields: only update if user entered a new non-empty value
        for json_key, env_key in (
            ("bybit_api_key", "BYBIT_API_KEY"),
            ("bybit_api_secret", "BYBIT_API_SECRET"),
            ("gemini_api_key", "GEMINI_API_KEY"),
            ("openai_api_key", "OPENAI_API_KEY"),
            ("anthropic_api_key", "ANTHROPIC_API_KEY"),
        ):
            val = str(payload.get(json_key) or "").strip()
            if val:
                updates[env_key] = val

        was_running = False
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                was_running = True
                self._logs.append("[GUI] 설정 변경으로 실행 중인 봇을 자동 정지합니다...")
                try:
                    proc.terminate()
                    proc.wait(timeout=5.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                self._proc = None
                self._started_at = None
            _upsert_env(self.env_path, updates)

        res = self.get_settings()
        res["stopped_for_edit"] = was_running
        return res

    def build_runner_args(self, settings: dict[str, Any]) -> list[str]:
        preset = settings["preset"]
        network = settings["network"]
        if preset == "ai_regime_safe":
            return ["ai-regime", "--state", "logs/ai_regime_safe_paper_state.json", "--capital", "10000", "--dd-brake"]
        if preset == "ai_regime":
            return ["ai-regime", "--state", "logs/ai_regime_paper_state.json", "--capital", "10000"]
        if preset in ("ross_1h", "ross_scanner"):
            variant = "1h_ema200" if preset == "ross_1h" else "scanner_15m"
            mode = "paper" if network == "paper" else "live"
            args = ["ross", "--variant", variant, "--mode", mode]
            if mode == "live" and network == "mainnet":
                args.append("--mainnet")
            return args

        cfg = STRATEGY_PRESETS[preset]["config"]
        if network == "paper":
            return ["paper", "--config", cfg, "--state", "paper_state.json"]
        args = ["live", "--config", cfg, "--confirm-live"]
        if network == "mainnet":
            args.append("--mainnet")
        return args

    def _log_reader(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        log_file = self.project_root / "logs" / "bot.log"
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        try:
            for line in proc.stdout:
                cleaned = line.rstrip("\r\n")
                if cleaned:
                    with self._lock:
                        self._logs.append(cleaned)
                    try:
                        print(cleaned, flush=True)
                    except Exception:
                        pass
                    try:
                        if log_file.exists() and log_file.stat().st_size > 5 * 1024 * 1024:
                            backup = log_file.with_suffix(".log.1")
                            try:
                                os.replace(log_file, backup)
                            except OSError:
                                log_file.write_text("", encoding="utf-8")
                        with open(log_file, "a", encoding="utf-8") as lf:
                            lf.write(cleaned + "\n")
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            rc = proc.poll()
            exit_msg = f"[GUI] 봇 프로세스 종료 (exit_code={rc})"
            try:
                print(exit_msg, flush=True)
            except Exception:
                pass
            with self._lock:
                self._logs.append(exit_msg)
                if rc not in (None, 0) and self._proc is proc:
                    last_line = self._logs[-2] if len(self._logs) >= 2 else ""
                    self._last_error = f"봇 비정상 종료 (code={rc}): {last_line}"

    def start_bot(self, confirm_mainnet: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self.get_status()

            settings = self.get_settings()
            network = settings["network"]
            preset = settings["preset"]

            if network == "mainnet" and preset not in ("ai_regime", "ai_regime_safe"):
                if not confirm_mainnet:
                    raise ValueError("실거래(Mainnet) 시작 전 확인 체크박스를 선택해 주세요.")
            if network in ("demo", "testnet", "mainnet") and preset not in ("ai_regime", "ai_regime_safe"):
                sec = settings["secrets"]
                if not (sec["bybit_api_key_set"] and sec["bybit_api_secret_set"]):
                    raise ValueError("Bybit API Key와 Secret을 먼저 입력하고 저장해 주세요.")

            runner_args = self.build_runner_args(settings)
            if getattr(sys, "frozen", False):
                cmd = [sys.executable, "--run-bot", *runner_args]
            else:
                cmd = [sys.executable, "-u", "-m", "src.execution.runner", *runner_args]

            child_env = os.environ.copy()
            child_env.update(self._read_env())
            child_env["PYTHONUNBUFFERED"] = "1"
            child_env["PYTHONIOENCODING"] = "utf-8"

            self._logs.clear()
            self._logs.append(f"[GUI] 시작 명령: {' '.join(runner_args)}")
            self._last_error = ""
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.project_root),
                    env=child_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
            except Exception as exc:
                self._last_error = str(exc)
                self._logs.append(f"[GUI] 시작 실패: {exc}")
                raise

            self._proc = proc
            self._started_at = time.time()
            self._active_strategy = preset
            self._active_network = network
            t = threading.Thread(target=self._log_reader, args=(proc,), daemon=True, name="GuiBotLogs")
            t.start()

        return self.get_status()

    def stop_bot(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                self._logs.append("[GUI] 사용자 요청으로 봇 중지 중...")
                try:
                    proc.terminate()
                    proc.wait(timeout=5.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            self._proc = None
            self._started_at = None
        return self.get_status()

    def reset_cooldown(self) -> dict[str, Any]:
        """Clear saved circuit-breaker cooldown in live_state.json so trading can resume cleanly."""
        state_file = self.project_root / "live_state.json"
        if not state_file.exists():
            return {"ok": True, "message": "live_state.json 파일이 없습니다."}
        data = json.loads(state_file.read_text(encoding="utf-8"))
        risk_state = data.get("risk_state")
        if isinstance(risk_state, dict):
            risk_state["cooldown_until_ms"] = None
            if data.get("equity"):
                risk_state["peak_equity"] = float(data["equity"])
            state_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        with self._lock:
            self._logs.append("[GUI] 서킷브레이커 쿨다운 및 peak_equity 기준점을 초기화했습니다.")
        return {"ok": True, "message": "서킷브레이커 쿨다운이 초기화되었습니다."}

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            pid = self._proc.pid if running and self._proc is not None else None
            uptime_sec = int(time.time() - self._started_at) if running and self._started_at else 0
            return {
                "running": running,
                "pid": pid,
                "uptime_seconds": uptime_sec,
                "active_strategy": self._active_strategy if running else "",
                "active_network": self._active_network if running else "",
                "last_error": self._last_error,
                "logs": list(self._logs)[-120:],
            }
