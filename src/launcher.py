"""All-in-one Moneymaker Launcher (Chart Server + Grok Desk + Mobile + Trading Bot).

Can be run directly via `python -m src.launcher` or packaged into a single
Windows executable (`Moneymaker.exe`) using `build_exe.bat` (PyInstaller).

Features:
- Works completely standalone even when `Moneymaker.exe` is copied alone to a new folder
- Interactive first-time `.env` setup wizard (Bybit API key + Free AI setup)
- Network selector: Bybit Demo / Bybit Testnet / Bybit Mainnet (with LIVE safety check) / Local Paper
- AI selector: Free Google Gemini API (with step-by-step free key guide) / Free Local Quant AI / Off / OpenAI / Claude
"""

from __future__ import annotations

import logging
import os
import shutil
import socket
import sys
import threading
import traceback
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv

from src.execution.chart_server import make_handler
from src.execution.runner import main as runner_main

GEMINI_STUDIO_URL = "https://aistudio.google.com/apikey"


def _configure_frozen_runtime() -> None:
    """Ensure UTF-8 console output and valid SSL CA certs in PyInstaller frozen mode."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    if not os.getenv("SSL_CERT_FILE"):
        try:
            import certifi  # type: ignore

            ca_path = certifi.where()
            if ca_path and Path(ca_path).exists():
                os.environ["SSL_CERT_FILE"] = ca_path
                os.environ.setdefault("REQUESTS_CA_BUNDLE", ca_path)
        except Exception:
            pass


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
    """Copy default config/, web/, and .env.example next to exe if missing."""
    for rel in ("config", "web"):
        dst = app_root / rel
        src = res_root / rel
        if not dst.exists() and src.exists():
            shutil.copytree(src, dst)
        elif dst.exists() and src.exists():
            # Copy any newly added bundled files without overwriting user edits
            for item in src.rglob("*"):
                if item.is_file():
                    target = dst / item.relative_to(src)
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, target)

    (app_root / "logs").mkdir(parents=True, exist_ok=True)

    env_path = app_root / ".env"
    env_example = app_root / ".env.example"
    if not env_example.exists() and (res_root / ".env.example").exists():
        shutil.copy2(res_root / ".env.example", env_example)
    if not env_path.exists():
        if env_example.exists():
            shutil.copy2(env_example, env_path)
        else:
            env_path.write_text(
                "# Moneymaker .env\n"
                "BYBIT_API_KEY=\n"
                "BYBIT_API_SECRET=\n"
                "BYBIT_TESTNET=true\n"
                "BYBIT_BASE_URL=https://api-demo.bybit.com\n"
                "AI_PROVIDER=gemini\n"
                "GEMINI_API_KEY=\n"
                "MONEYMAKER_AI_MODE=gemini\n",
                encoding="utf-8",
            )


def is_real_secret(val: str | None) -> bool:
    """Return True if an API key looks like a real user-configured secret."""
    if not val:
        return False
    v = val.strip()
    if len(v) < 8:
        return False
    low = v.lower()
    return not any(
        token in low
        for token in ("your_", "placeholder", "changeme", "example", "replace_me")
    )


def mask_secret(val: str | None) -> str:
    if not is_real_secret(val):
        return "미설정"
    v = (val or "").strip()
    if len(v) <= 8:
        return v[:2] + "****"
    return f"{v[:4]}****{v[-4:]}"


def upsert_env_vars(env_path: Path, updates: dict[str, str]) -> None:
    """Safely update or append KEY=VALUE entries in `.env` while preserving comments."""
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

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    for k, v in updates.items():
        os.environ[k] = v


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
) -> tuple[ThreadingHTTPServer | None, int]:
    """Start Supercharts + Grok Desk + Mobile Monitor HTTP server in background."""
    html_path = app_root / "web" / "diagonal_trendline_chart.html"
    if not html_path.exists():
        html_path = res_root / "web" / "diagonal_trendline_chart.html"

    server: ThreadingHTTPServer | None = None
    bound_port = port
    for candidate in range(port, port + 10):
        # On Windows, SO_REUSEADDR allows 0.0.0.0:port to bind even when another
        # process holds 127.0.0.1:port. Probe 127.0.0.1 first so both 127.0.0.1
        # and LAN IP always hit our newly started Moneymaker server.
        in_use_loopback = False
        try:
            with socket.create_connection(("127.0.0.1", candidate), timeout=0.15):
                in_use_loopback = True
        except OSError:
            pass
        if in_use_loopback:
            continue
        try:
            server = ThreadingHTTPServer((host, candidate), make_handler(app_root, html_path))
            bound_port = candidate
            break
        except OSError:
            continue

    if server is None:
        print(f"[차트 서버] 포트 {port}~{port+9} 가 모두 사용 중입니다.")
        return None, port

    if bound_port != port:
        print(f"[차트 서버] 기본 포트 {port} 사용 중 → {bound_port} 포트로 자동 전환했습니다.")

    thread = threading.Thread(target=server.serve_forever, name="ChartServer", daemon=True)
    thread.start()
    local_ip = _get_local_ip()
    print(f"[차트 서버] PC 차트 & 그록데스크 : http://127.0.0.1:{bound_port}")
    print(f"[모바일   ] 폰 실시간 모니터     : http://{local_ip}:{bound_port}/mobile")
    return server, bound_port


def _print_env_status(env_path: Path) -> None:
    bybit_status = mask_secret(os.getenv("BYBIT_API_KEY"))
    ai_mode = (os.getenv("MONEYMAKER_AI_MODE") or "").strip().lower()
    gem_ok = is_real_secret(os.getenv("GEMINI_API_KEY"))
    oai_ok = is_real_secret(os.getenv("OPENAI_API_KEY"))
    ant_ok = is_real_secret(os.getenv("ANTHROPIC_API_KEY"))

    if ai_mode == "off":
        ai_status = "OFF (순수 퀀트 모드)"
    elif ai_mode == "local":
        ai_status = "무료 로컬 정량 AI (키 불필요)"
    elif gem_ok:
        ai_status = f"무료 Google Gemini ({mask_secret(os.getenv('GEMINI_API_KEY'))})"
    elif oai_ok:
        ai_status = f"OpenAI GPT ({mask_secret(os.getenv('OPENAI_API_KEY'))})"
    elif ant_ok:
        ai_status = f"Anthropic Claude ({mask_secret(os.getenv('ANTHROPIC_API_KEY'))})"
    else:
        ai_status = "미설정 (무료 Gemini 또는 무료 로컬 AI 선택 가능)"

    xfer_mode = (os.getenv("BYBIT_AUTO_SWEEP_TRANSFER") or "").strip().lower()
    if xfer_mode in ("universal", "sub_to_main", "main", "true", "1", "yes"):
        sub_uid = (os.getenv("BYBIT_SUB_UID") or "").strip()
        main_uid = (os.getenv("BYBIT_MAIN_UID") or "").strip()
        to_acct = (os.getenv("BYBIT_SWEEP_TO_ACCOUNT") or "FUND").strip().upper()
        xfer_status = f"ON (서브 {sub_uid or '?'} -> 메인 {main_uid or '?'} {to_acct} 자동 이체)"
    elif xfer_mode in ("internal", "inter", "same_uid"):
        to_acct = (os.getenv("BYBIT_SWEEP_TO_ACCOUNT") or "FUND").strip().upper()
        xfer_status = f"ON (같은 계좌 내 UNIFIED -> {to_acct} 자동 격리)"
    else:
        xfer_status = "OFF (목표 도달 시 수동 이체 안내)"

    print("--------------------------------------------------------")
    print(f"  현재 설정 파일 : {env_path}")
    print(f"  Bybit API 키   : {bybit_status}")
    print(f"  AI 보조 엔진   : {ai_status}")
    print(f"  자동 금고 이체 : {xfer_status}")
    print("--------------------------------------------------------")


def run_bybit_key_wizard(env_path: Path, network_label: str) -> bool:
    """Guide a first-time user to enter Bybit API key & secret into `.env`."""
    print()
    print("========================================================")
    print(f"  🔑 Bybit API 키 설정 마법사 ({network_label})")
    print("========================================================")
    if "Mainnet" in network_label:
        print("  [발급 방법 - 바이비트 실거래(Mainnet)]")
        print("  1) https://www.bybit.com 로그인 → 우측 상단 프로필 → API")
        print("  2) [Create New Key] → [System-generated API Keys]")
        print("  3) 권한: 'Read-Write' 선택 → 'Contract / Unified Trading' 체크")
        print("     (⚠️ 보안상 '출금(Withdraw)' 권한은 절대 체크하지 마세요!)")
        print("  4) 선물 계좌는 Hedge Mode(양방향), 10x Cross 권장")
    elif "Testnet" in network_label:
        print("  [발급 방법 - 바이비트 테스트넷(Testnet)]")
        print("  1) https://testnet.bybit.com 가입/로그인 → 프로필 → API")
        print("  2) [Create New Key] → Read-Write + Contract/Unified Trading 체크")
    else:
        print("  [발급 방법 - 바이비트 데모 트레이딩(Demo, 추천!)]")
        print("  1) https://www.bybit.com 로그인 → 우측 상단 [Demo Trading] 전환")
        print("  2) Demo 상태에서 프로필 → API → [Create New Key]")
        print("  3) 권한: 'Read-Write' + 'Unified Trading / Contract' 체크")
        print("  4) 가상 자금(USDT) 무료 충전 후 바로 실전과 동일하게 테스트 가능!")
    print()
    print("  ※ 직접 메모장으로 .env 파일을 편집하려면 'edit' 를 입력하세요.")
    print()

    api_key = input("  BYBIT_API_KEY 입력 (취소=Enter): ").strip()
    if not api_key:
        return False
    if api_key.lower() == "edit":
        if sys.platform == "win32":
            os.startfile(str(env_path))  # type: ignore[attr-defined]
        print(f"  [안내] {env_path} 파일을 저장한 뒤 다시 진행해 주세요.")
        input("  저장 완료 후 Enter...")
        load_dotenv(env_path, override=True)
        return is_real_secret(os.getenv("BYBIT_API_KEY")) and is_real_secret(os.getenv("BYBIT_API_SECRET"))

    api_secret = input("  BYBIT_API_SECRET 입력: ").strip()
    if not api_secret:
        print("  [취소] API Secret이 비어 있어 저장하지 않았습니다.")
        return False

    upsert_env_vars(
        env_path,
        {
            "BYBIT_API_KEY": api_key,
            "BYBIT_API_SECRET": api_secret,
        },
    )
    print(f"  ✅ Bybit API 키가 {env_path.name} 에 안전하게 저장되었습니다!")
    return True


def run_ai_setup_wizard(env_path: Path) -> None:
    """Let user pick Free Gemini / Free Local AI / AI Off / Paid OpenAI or Claude."""
    print()
    print("========================================================")
    print("  🤖 AI 보조 엔진 선택 (무료 옵션 지원)")
    print("========================================================")
    print("  1. [무료 추천] Google Gemini AI (신용카드 불필요, 무료 키 1분 발급)")
    print("     - Grok Desk 실시간 차트 질의응답 + 3레이어 이상 AI Gate 지원")
    print("  2. [무료 키없음] 로컬 정량 AI 엔진 (API 키 없이 100% 오프라인 무료)")
    print("     - 외부 API 호출 없이 차트 지표·빗각·박스권 기반 정량 분석 제공")
    print("  3. AI 끄기 (순수 퀀트 알고리즘만 실행, 외부 호출 0)")
    print("  4. 유료 AI 사용 (OpenAI GPT 또는 Anthropic Claude 키 입력)")
    print("  Enter. 현재 설정 유지")
    choice = input("번호 입력 [Enter=현재 유지]: ").strip()

    if not choice:
        return

    if choice == "1":
        cur_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not is_real_secret(cur_key):
            print()
            print("  [Google Gemini 무료 API 키 발급 3단계 (카드 등록 X)]")
            print(f"  1) {GEMINI_STUDIO_URL} 접속 후 구글 로그인")
            print("  2) [Create API key] 버튼 클릭 → 생성된 키(AIza...) 복사")
            print("  3) 아래에 붙여넣기 (Enter만 누르면 무료 로컬 AI로 자동 전환)")
            open_web = input("  지금 발급 페이지를 브라우저로 열까요? [y/N]: ").strip().lower()
            if open_web == "y":
                try:
                    webbrowser.open(GEMINI_STUDIO_URL)
                except Exception:
                    pass
            new_key = input("  GEMINI_API_KEY 붙여넣기: ").strip()
            if is_real_secret(new_key):
                upsert_env_vars(
                    env_path,
                    {
                        "AI_PROVIDER": "gemini",
                        "GEMINI_API_KEY": new_key,
                        "MONEYMAKER_AI_MODE": "gemini",
                    },
                )
                print("  ✅ 무료 Google Gemini AI 키가 .env 에 저장되었습니다!")
            else:
                upsert_env_vars(env_path, {"MONEYMAKER_AI_MODE": "local"})
                print("  ℹ️ 키가 입력되지 않아 [무료 로컬 정량 AI] 모드로 설정했습니다.")
        else:
            upsert_env_vars(
                env_path,
                {"AI_PROVIDER": "gemini", "MONEYMAKER_AI_MODE": "gemini"},
            )
            print("  ✅ 기존 Google Gemini API 키를 사용합니다.")
    elif choice == "2":
        upsert_env_vars(env_path, {"MONEYMAKER_AI_MODE": "local"})
        print("  ✅ [무료 로컬 정량 AI] 모드로 설정되었습니다. (API 키/비용 0원)")
    elif choice == "3":
        upsert_env_vars(env_path, {"MONEYMAKER_AI_MODE": "off"})
        print("  ✅ AI Gate를 끄고 순수 퀀트 전략만 실행합니다.")
    elif choice == "4":
        prov = input("  제공자 선택 (1=OpenAI, 2=Claude) [1]: ").strip() or "1"
        if prov == "2":
            k = input("  ANTHROPIC_API_KEY 입력: ").strip()
            if is_real_secret(k):
                upsert_env_vars(
                    env_path,
                    {
                        "AI_PROVIDER": "claude",
                        "ANTHROPIC_API_KEY": k,
                        "MONEYMAKER_AI_MODE": "claude",
                    },
                )
                print("  ✅ Anthropic Claude 설정이 저장되었습니다.")
        else:
            k = input("  OPENAI_API_KEY 입력: ").strip()
            if is_real_secret(k):
                upsert_env_vars(
                    env_path,
                    {
                        "AI_PROVIDER": "openai",
                        "OPENAI_API_KEY": k,
                        "MONEYMAKER_AI_MODE": "openai",
                    },
                )
                print("  ✅ OpenAI GPT 설정이 저장되었습니다.")


def run_first_time_setup_if_needed(env_path: Path) -> None:
    """Prompt beginner-friendly setup wizard if `.env` has no real keys configured yet."""
    has_bybit = is_real_secret(os.getenv("BYBIT_API_KEY"))
    has_ai_mode = bool((os.getenv("MONEYMAKER_AI_MODE") or "").strip())
    has_ai_key = (
        is_real_secret(os.getenv("GEMINI_API_KEY"))
        or is_real_secret(os.getenv("OPENAI_API_KEY"))
        or is_real_secret(os.getenv("ANTHROPIC_API_KEY"))
    )
    if has_bybit and (has_ai_mode or has_ai_key):
        return

    print()
    print("========================================================")
    print("  👋 Moneymaker 첫 실행 초기 설정 안내")
    print("========================================================")
    print("  .env 파일에 API 키 또는 AI 설정이 아직 완료되지 않았습니다.")
    print("  지금 간단한 마법사로 설정하거나, 나중에 메뉴에서 설정할 수 있습니다.")
    ans = input("  지금 초기 설정 마법사를 진행할까요? [Y/n]: ").strip().lower()
    if ans in ("", "y", "yes"):
        if not has_bybit:
            run_bybit_key_wizard(env_path, "Bybit Demo Trading (권장)")
        run_ai_setup_wizard(env_path)


def _run_launcher() -> int:
    _configure_frozen_runtime()
    app_root = resolve_app_root()
    res_root = resolve_resource_root()
    os.chdir(app_root)
    _ensure_runtime_files(app_root, res_root)
    env_path = app_root / ".env"
    load_dotenv(env_path, override=True)

    from logging.handlers import RotatingFileHandler

    log_file = app_root / "logs" / "bot.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            RotatingFileHandler(
                log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
            ),
        ],
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    if len(sys.argv) >= 2 and sys.argv[1] == "--run-bot":
        return runner_main(sys.argv[2:])

    use_cli = "--cli" in sys.argv[1:]
    direct_gui = "--gui" in sys.argv[1:]

    print("========================================================")
    print("  🚀 MONEYMAKER ALL-IN-ONE LAUNCHER")
    print("  - 차트 · AI · 봇 설정/제어 통합 실행")
    print("========================================================")
    _print_env_status(env_path)

    # LAN bind keeps the phone monitor working; set MONEYMAKER_CHART_HOST=127.0.0.1 for local-only.
    # Remote clients can only read; POSTs from the LAN need MONEYMAKER_CHART_TOKEN.
    chart_host = os.getenv("MONEYMAKER_CHART_HOST", "").strip() or "0.0.0.0"
    server, chart_port = start_chart_server_thread(app_root, res_root, host=chart_host, port=8765)
    lan_ip = _get_local_ip()
    chart_url = f"http://127.0.0.1:{chart_port}/"
    lan_url = f"http://{lan_ip}:{chart_port}/"
    control_url = f"http://127.0.0.1:{chart_port}/control"
    print(f"[웹 GUI   ] 차트 (로컬)          : {chart_url}")
    if lan_ip != "127.0.0.1":
        print(f"[웹 GUI   ] 차트 (내부망 IP)     : {lan_url}")
    print(f"[제어 센터] 전체 설정 페이지     : {control_url}")

    if not use_cli:
        target_url = control_url if direct_gui else chart_url
        try:
            webbrowser.open(target_url)
        except Exception:
            pass
        print("\n브라우저에서 차트가 열렸습니다. 우측 상단 [⚙️ 봇 설정] · [▶ 봇 시작] 버튼으로 조작하세요.")
        print("프로그램을 종료하려면 Ctrl + C 를 누르세요.")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            if server is not None:
                ctrl = getattr(server.RequestHandlerClass, "bot_controller", None)
                if ctrl is not None:
                    try:
                        ctrl.stop_bot()
                    except Exception:
                        pass
                server.shutdown()
        return 0

    run_first_time_setup_if_needed(env_path)
    try:
        webbrowser.open(chart_url)
    except Exception:
        pass

    while True:
        print()
        print("[1] 실행 네트워크 / 모드 선택:")
        print("  0. 웹 GUI 설정·제어센터 (권장)                 [브라우저에서 API키·전략·시작/중지 전부 설정]")
        print("  1. Bybit Demo Trading  (api-demo.bybit.com)    [가상자금·실제시세]")
        print("  2. Bybit Testnet       (api-testnet.bybit.com) [테스트넷]")
        print("  3. Bybit Mainnet       (api.bybit.com)         [⚠️ 실거래 - 실제 자금]")
        print("  4. 로컬 페이퍼 트레이딩                        [API 키 불필요, 100% 무료]")
        print("  5. 차트 + 그록데스크만 실행                    [봇 꺼둠]")
        print("  S. 초기 설정 마법사 (.env Bybit 키 / 무료 AI 재설정)")
        mode = input("번호 입력 [Enter=0]: ").strip().upper() or "0"

        if mode == "S":
            net_pick = input("  Bybit 키를 새로 입력할까요? [y/N]: ").strip().lower()
            if net_pick == "y":
                run_bybit_key_wizard(env_path, "Bybit API")
            run_ai_setup_wizard(env_path)
            cur_xfer = (os.getenv("BYBIT_AUTO_SWEEP_TRANSFER") or "false").strip().lower()
            cur_on = cur_xfer in ("internal", "inter", "same_uid", "universal", "sub_to_main", "main", "true", "1", "yes")
            xfer_ans = input(
                f"  자동 금고 격리 (UNIFIED → FUND) 를 켤까요? (현재: {'ON' if cur_on else 'OFF'}) [y/N/Enter=유지]: "
            ).strip().lower()
            if xfer_ans == "y":
                upsert_env_vars(env_path, {
                    "BYBIT_AUTO_SWEEP_TRANSFER": "internal",
                    "BYBIT_SWEEP_TO_ACCOUNT": "FUND",
                })
                os.environ["BYBIT_AUTO_SWEEP_TRANSFER"] = "internal"
                os.environ["BYBIT_SWEEP_TO_ACCOUNT"] = "FUND"
            elif xfer_ans == "n":
                upsert_env_vars(env_path, {"BYBIT_AUTO_SWEEP_TRANSFER": "false"})
                os.environ["BYBIT_AUTO_SWEEP_TRANSFER"] = "false"
            _print_env_status(env_path)
            continue
        break

    if mode in ("0", "5"):
        if mode == "0":
            print("\n웹 GUI 제어 센터(http://127.0.0.1:8765/control)에서 모든 설정과 봇 시작/중지를 조작하세요.")
        else:
            print("\n차트 서버만 실행 중입니다.")
        print("종료하려면 Ctrl + C 를 누르세요.")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            if server is not None:
                server.shutdown()
        return 0

    # Let user review/change AI mode quickly before starting bot
    run_ai_setup_wizard(env_path)

    print()
    print("[2] 전략 성향 선택:")
    print("  1. 공격형 (2.0배 스윕 · 1회차 AI 뉴스/장세 게이트 · 장기 수익 극대화)")
    print("  2. 방어형 (L2 부분 언와인드 · 1회차 AI 뉴스/장세 게이트 · 최저 MDD)")
    print("  3. AI 장세 스위칭 (A+B 하이브리드 · ML+뉴스 자동 전략 전환 · 페이퍼 검증)")
    preset = input("번호 입력 [Enter=1]: ").strip() or "1"

    if preset == "3":
        print()
        print("  [AI 장세 스위칭 리스크 옵션]")
        print("    1. 기본 1.0배 (6대 무기 · 최고 복리, 권장)")
        print("    2. 변동성+DD 브레이크 안전형 (최악 1일 손실 절반 축소 · MDD 방어)")
        sub_opt = input("  옵션 선택 [Enter=1]: ").strip() or "1"
        use_dd_brake = sub_opt == "2"
        state_file = "logs/ai_regime_safe_paper_state.json" if use_dd_brake else "logs/ai_regime_paper_state.json"
        print()
        print("========================================================")
        print("  모드      : AI 장세 스위칭 A+B 하이브리드 (안전 페이퍼 검증)")
        print("  엔진      : Rolling-240d ML (6대 무기) + 실시간 뉴스/공포탐욕 LLM")
        print("  리스크    :", "변동성+DD 브레이크 안전형" if use_dd_brake else "기본 1.0배 (최고 복리)")
        print("  상태 파일 :", state_file)
        print("  AI 모드   :", os.getenv("MONEYMAKER_AI_MODE", "gemini"))
        print("  중지 방법 : Ctrl + C")
        print("========================================================")
        print()
        try:
            ar_args = ["ai-regime", "--state", state_file, "--capital", "10000"]
            if use_dd_brake:
                ar_args.append("--dd-brake")
            return runner_main(ar_args)
        except KeyboardInterrupt:
            print("\n[안내] 사용자 요청으로 AI 장세 스위칭을 종료합니다.")
            return 0
        finally:
            if server is not None:
                server.shutdown()

    if preset == "2":
        config_path = "config/settings_sweep_defensive.yaml"
        style_label = "방어형 (L2 부분 언와인드 · 1회차 AI 게이트)"
    else:
        config_path = "config/settings_sweep_aggressive.yaml"
        style_label = "공격형 (2.0배 스윕 · 1회차 AI 게이트)"

    comp_label = "90/10 래칫 복리 (상한 없음 · 청산 시 남은 자산 10% · 하한 $1,000)"
    os.environ["MONEYMAKER_COMPOUND_MODE"] = "ratchet"

    cur_xfer = (os.getenv("BYBIT_AUTO_SWEEP_TRANSFER") or "false").strip().lower()
    if cur_xfer in ("universal", "sub_to_main", "main", "true", "1", "yes"):
        auto_xfer_label = "ON (서브→메인 FUND 자동 격리)"
    elif cur_xfer in ("internal", "inter", "same_uid"):
        auto_xfer_label = "ON (같은 계좌 UNIFIED→FUND 자동 격리)"
    else:
        auto_xfer_label = "OFF (S 메뉴에서 변경 가능)"

    try:
        if mode == "4":
            print()
            print("========================================================")
            print("  모드      : 로컬 페이퍼 트레이딩 (무료)")
            print(f"  전략 성향 : {style_label} ({config_path})")
            print(f"  복리 방식 : {comp_label}")
            print("  중지 방법 : Ctrl + C")
            print("========================================================")
            print()
            return runner_main([
                "paper",
                "--config",
                config_path,
                "--state",
                "paper_state.json",
            ])

        is_mainnet = mode == "3"
        if is_mainnet:
            print()
            print("========================================================")
            print("  ⚠️  경고: Bybit MAINNET (실거래) 모드를 선택했습니다!")
            print("  - 실제 USDT 자금으로 주문이 체결됩니다.")
            print("  - 전체 시드의 10%($1,000 등)만 넣은 서브계정 사용을 강력 권장합니다.")
            print("========================================================")
            confirm = input("  실거래를 시작하려면 대문자로 LIVE 를 입력하세요: ").strip()
            if confirm != "LIVE":
                print("  [취소] 'LIVE'가 입력되지 않아 안전하게 종료합니다.")
                return 0
            net_label = "Bybit Mainnet (실거래)"
            os.environ["BYBIT_TESTNET"] = "false"
            os.environ["BYBIT_BASE_URL"] = "https://api.bybit.com"
        elif mode == "2":
            net_label = "Bybit Testnet"
            os.environ["BYBIT_TESTNET"] = "true"
            os.environ["BYBIT_BASE_URL"] = "https://api-testnet.bybit.com"
        else:
            net_label = "Bybit Demo Trading"
            os.environ["BYBIT_TESTNET"] = "true"
            os.environ["BYBIT_BASE_URL"] = "https://api-demo.bybit.com"
            auto_xfer_label = "OFF (Demo에서는 거래소 정책상 미지원)"

        if not (is_real_secret(os.getenv("BYBIT_API_KEY")) and is_real_secret(os.getenv("BYBIT_API_SECRET"))):
            ok = run_bybit_key_wizard(env_path, net_label)
            if not ok:
                print("\n[안내] Bybit API 키가 없어 실행을 중단합니다.")
                input("Enter를 눌러 종료하세요...")
                return 1

        print()
        print("========================================================")
        print(f"  네트워크  : {net_label} ({os.environ['BYBIT_BASE_URL']})")
        print(f"  전략 성향 : {style_label} ({config_path})")
        print(f"  복리 방식 : {comp_label}")
        print(f"  자동 격리 : {auto_xfer_label}")
        print(f"  AI 모드   : {os.getenv('MONEYMAKER_AI_MODE', 'gemini')}")
        print("  중지 방법 : Ctrl + C")
        print("========================================================")
        print()

        cli_args = [
            "live",
            "--config",
            config_path,
            "--confirm-live",
        ]
        if is_mainnet:
            cli_args.append("--mainnet")
        return runner_main(cli_args)
    except KeyboardInterrupt:
        print("\n[안내] 사용자 요청으로 Moneymaker를 종료합니다.")
        return 0
    finally:
        if server is not None:
            server.shutdown()


def main() -> int:
    try:
        return _run_launcher()
    except Exception:
        print("\n========================================================")
        print("  ❌ 실행 중 오류가 발생했습니다. 아래 내용을 확인해 주세요.")
        print("========================================================")
        traceback.print_exc()
        print()
        try:
            input("창을 닫으려면 Enter를 누르세요...")
        except EOFError:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
