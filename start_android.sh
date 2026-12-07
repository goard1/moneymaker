#!/usr/bin/env bash
# ==============================================================================
# Moneymaker 24/7 Android Server Script (HomeDroid SSH / Termux)
#
# Usage:
#   bash start_android.sh          # 초기 세팅 + 24시간 자동 재시작(Watchdog) 실행
#   bash start_android.sh status   # 실행 상태 및 접속 주소 확인
#   bash start_android.sh logs     # 실시간 봇 로그 보기 (Ctrl+C로 빠져나옴)
#   bash start_android.sh stop     # 차트 서버 + 자동매매 봇 안전 종료
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p logs
PID_BOT="logs/android_bot.pid"
PID_CHART="logs/android_chart.pid"
PORT="${MONEYMAKER_PORT:-8765}"

get_ip() {
    local ip=""
    if command -v ip >/dev/null 2>&1; then
        ip="$(ip route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}' || true)"
    fi
    if [ -z "$ip" ] && command -v hostname >/dev/null 2>&1; then
        ip="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
    fi
    echo "${ip:-127.0.0.1}"
}

is_running() {
    local pidfile="$1"
    if [ -f "$pidfile" ]; then
        local pid
        pid="$(cat "$pidfile" 2>/dev/null || true)"
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

stop_all() {
    echo "[중지] Moneymaker 안드로이드 서버를 종료합니다..."
    for pf in "$PID_BOT" "$PID_CHART"; do
        if [ -f "$pf" ]; then
            local pid
            pid="$(cat "$pf" 2>/dev/null || true)"
            if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
                # Kill child processes + watchdog loop
                pkill -P "$pid" 2>/dev/null || true
                kill "$pid" 2>/dev/null || true
            fi
            rm -f "$pf"
        fi
    done
    if command -v tmux >/dev/null 2>&1; then
        tmux kill-session -t moneymaker 2>/dev/null || true
    fi
    echo "[완료] 안전하게 종료되었습니다."
}

show_status() {
    local ip
    ip="$(get_ip)"
    echo "========================================================"
    echo "  📱 MONEYMAKER ANDROID SERVER STATUS"
    echo "========================================================"
    if is_running "$PID_CHART"; then
        echo "  차트 서버 : 실행 중 (PID $(cat "$PID_CHART"))"
    else
        echo "  차트 서버 : 중지됨"
    fi
    if is_running "$PID_BOT"; then
        echo "  자동매매봇: 실행 중 (PID $(cat "$PID_BOT"))"
    else
        echo "  자동매매봇: 중지됨"
    fi
    echo "  PC 차트   : http://${ip}:${PORT}"
    echo "  모바일    : http://${ip}:${PORT}/mobile"
    echo "  로그 확인 : bash start_android.sh logs"
    echo "========================================================"
}

case "${1:-start}" in
    stop)
        stop_all
        exit 0
        ;;
    status)
        show_status
        exit 0
        ;;
    logs)
        touch logs/bot.log
        tail -n 60 -f logs/bot.log
        exit 0
        ;;
esac

echo "========================================================"
echo "  📱 MONEYMAKER 24/7 ANDROID SERVER SETUP (HomeDroid / Termux)"
echo "========================================================"

# 1. Prevent Android Doze sleep if running inside Termux
if command -v termux-wake-lock >/dev/null 2>&1; then
    termux-wake-lock || true
    echo "[Android] termux-wake-lock 활성화 완료 (절전 방지)"
fi

# 2. Check / install Python 3 & git
if ! command -v python3 >/dev/null 2>&1; then
    if command -v pkg >/dev/null 2>&1; then
        echo "[설치] Termux 패키지(python, git, python-numpy) 설치 중..."
        pkg update -y && pkg install -y python git python-numpy
    else
        echo "[오류] python3 가 설치되어 있지 않습니다. HomeDroid/리눅스 환경에 python3를 먼저 설치해 주세요."
        exit 1
    fi
fi

# 3. Create virtualenv (inherit Termux system-site-packages so numpy compiles 0s on ARM64)
if [ ! -d ".venv" ]; then
    echo "[환경] Python 가상환경(.venv) 생성 중..."
    python3 -m venv --system-site-packages .venv || python3 -m venv .venv
fi
PY_EXE="$SCRIPT_DIR/.venv/bin/python"

# 4. Install lightweight runtime packages (skip heavy optional packages if not needed)
if ! "$PY_EXE" -c "import httpx, websockets, pydantic, yaml, dotenv" >/dev/null 2>&1; then
    echo "[패키지] 필수 파이썬 패키지 설치 중... (최초 1회, 1~2분 소요)"
    "$PY_EXE" -m pip install -q --upgrade pip
    "$PY_EXE" -m pip install -q httpx websockets pydantic pyyaml python-dotenv numpy pandas
fi

# 5. Ensure .env exists & interactive first-time key setup
if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        cp .env.example .env
    else
        touch .env
    fi
fi

set -a
# shellcheck disable=SC1091
source .env 2>/dev/null || true
set +a

upsert_env() {
    local k="$1"
    local v="$2"
    "$PY_EXE" -c "
from pathlib import Path
p = Path('.env')
lines = p.read_text(encoding='utf-8').splitlines() if p.exists() else []
out, found = [], False
for ln in lines:
    if ln.strip() and not ln.strip().startswith('#') and '=' in ln and ln.split('=',1)[0].strip() == '$k':
        out.append('$k=$v')
        found = True
    else:
        out.append(ln)
if not found:
    out.append('$k=$v')
p.write_text('\n'.join(out) + '\n', encoding='utf-8')
"
}

echo ""
echo "[1] 실행 네트워크 선택:"
echo "  1. Bybit Demo Trading  (api-demo.bybit.com)    [가상자금·실제시세, 권장]"
echo "  2. Bybit Testnet       (api-testnet.bybit.com) [테스트넷]"
echo "  3. Bybit Mainnet       (api.bybit.com)         [⚠️ 실거래 - 실제 자금]"
echo "  4. 로컬 페이퍼 트레이딩                        [API 키 불필요, 무료]"
read -r -p "번호 입력 [Enter=1]: " NET_CHOICE
NET_CHOICE="${NET_CHOICE:-1}"

BOT_SUBCMD="live"
EXTRA_FLAGS="--confirm-live"
if [ "$NET_CHOICE" = "4" ]; then
    BOT_SUBCMD="paper"
    EXTRA_FLAGS="--state paper_state.json"
elif [ "$NET_CHOICE" = "3" ]; then
    echo ""
    echo "⚠️  경고: Bybit MAINNET (실거래) 모드를 선택했습니다!"
    read -r -p "실거래를 시작하려면 대문자로 LIVE 를 입력하세요: " LIVE_OK
    if [ "$LIVE_OK" != "LIVE" ]; then
        echo "[취소] LIVE 미입력으로 종료합니다."
        exit 0
    fi
    upsert_env "BYBIT_TESTNET" "false"
    upsert_env "BYBIT_BASE_URL" "https://api.bybit.com"
    EXTRA_FLAGS="--confirm-live --mainnet"
elif [ "$NET_CHOICE" = "2" ]; then
    upsert_env "BYBIT_TESTNET" "true"
    upsert_env "BYBIT_BASE_URL" "https://api-testnet.bybit.com"
else
    upsert_env "BYBIT_TESTNET" "true"
    upsert_env "BYBIT_BASE_URL" "https://api-demo.bybit.com"
fi

if [ "$BOT_SUBCMD" = "live" ]; then
    if [ -z "${BYBIT_API_KEY:-}" ] || [[ "${BYBIT_API_KEY:-}" == *"your_"* ]]; then
        echo ""
        echo "[초기 설정] Bybit API 키를 입력해 주세요 (.env에 자동 저장됩니다):"
        read -r -p "  BYBIT_API_KEY    : " NEW_KEY
        read -r -p "  BYBIT_API_SECRET : " NEW_SEC
        if [ -z "$NEW_KEY" ] || [ -z "$NEW_SEC" ]; then
            echo "[오류] API 키가 비어 있어 중단합니다."
            exit 1
        fi
        upsert_env "BYBIT_API_KEY" "$NEW_KEY"
        upsert_env "BYBIT_API_SECRET" "$NEW_SEC"
    fi
fi

echo ""
echo "[2] 전략 프리셋 선택 (L3+ AI 게이트 실제 차단 ON):"
echo "  1. Profit Sweep 공격형      - RSI 38/62 · ATR 0.60 [실시장 검증 1위, 권장]"
echo "  2. Profit Sweep 적극 진입형 - RSI 46/54 · ATR 0.00 [횡보장 전용 고회전]"
read -r -p "번호 입력 [Enter=1]: " PRESET_CHOICE
PRESET_CHOICE="${PRESET_CHOICE:-1}"
if [ "$PRESET_CHOICE" = "2" ]; then
    CFG_FILE="config/settings_sweep_active.yaml"
else
    CFG_FILE="config/settings_sweep_aggressive.yaml"
fi

echo ""
echo "[3] 복리 방식 선택 (계좌 분리 유지):"
echo "  1. [기본/추천] 90/10 래칫 복리 (10% 지속 재투자 · 청산 시 초과분 절반 감속)"
echo "  2. [대자본형] 계단식 10% 복리 ($10,000+ 이후 10% 증액)"
echo "  3. [초보수형] 고정 $1,000 (복리 OFF)"
read -r -p "번호 입력 [Enter=1]: " COMP_CHOICE
COMP_CHOICE="${COMP_CHOICE:-1}"
case "$COMP_CHOICE" in
    2) upsert_env "MONEYMAKER_COMPOUND_MODE" "step10" ;;
    3) upsert_env "MONEYMAKER_COMPOUND_MODE" "fixed" ;;
    *) upsert_env "MONEYMAKER_COMPOUND_MODE" "ratchet" ;;
esac

echo ""
echo "[4] AI 보조 엔진 선택:"
echo "  1. 무료 Google Gemini AI (aistudio.google.com/apikey)"
echo "  2. 무료 로컬 정량 AI (API 키 불필요, 100% 무료)"
echo "  3. AI 끄기 (순수 퀀트만 실행)"
echo "  Enter. 현재 .env 유지"
read -r -p "번호 입력 [Enter=유지]: " AI_CHOICE
if [ "$AI_CHOICE" = "1" ]; then
    if [ -z "${GEMINI_API_KEY:-}" ] || [[ "${GEMINI_API_KEY:-}" == *"your_"* ]]; then
        read -r -p "  GEMINI_API_KEY 입력 (없으면 Enter -> 로컬 AI): " GKEY
        if [ -n "$GKEY" ]; then
            upsert_env "AI_PROVIDER" "gemini"
            upsert_env "GEMINI_API_KEY" "$GKEY"
            upsert_env "MONEYMAKER_AI_MODE" "gemini"
        else
            upsert_env "MONEYMAKER_AI_MODE" "local"
        fi
    else
        upsert_env "MONEYMAKER_AI_MODE" "gemini"
    fi
elif [ "$AI_CHOICE" = "2" ]; then
    upsert_env "MONEYMAKER_AI_MODE" "local"
elif [ "$AI_CHOICE" = "3" ]; then
    upsert_env "MONEYMAKER_AI_MODE" "off"
fi

# Stop any previous instance cleanly before starting
stop_all >/dev/null 2>&1 || true

# 6. Start Chart Server + Grok Desk + Mobile Monitor in background watchdog
nohup bash -c "
cd '$SCRIPT_DIR'
while true; do
    '$PY_EXE' -m src.execution.chart_server --host '${MONEYMAKER_CHART_HOST:-0.0.0.0}' --port '$PORT' >> logs/chart_server.log 2>&1 || true
    sleep 5
done
" >/dev/null 2>&1 &
echo $! > "$PID_CHART"

# 7. Start Trading Bot in 24/7 auto-restart watchdog loop
nohup bash -c "
cd '$SCRIPT_DIR'
while true; do
    set -a
    source .env 2>/dev/null || true
    set +a
    echo \"\$(date '+%Y-%m-%d %H:%M:%S') [WATCHDOG] Starting Moneymaker ($BOT_SUBCMD, $CFG_FILE)...\" >> logs/bot.log
    '$PY_EXE' -m src.execution.runner $BOT_SUBCMD --config '$CFG_FILE' $EXTRA_FLAGS >> logs/bot.log 2>&1 || true
    echo \"\$(date '+%Y-%m-%d %H:%M:%S') [WATCHDOG] Bot exited; restarting in 10s...\" >> logs/bot.log
    sleep 10
done
" >/dev/null 2>&1 &
echo $! > "$PID_BOT"

sleep 1
echo ""
show_status
echo "  ※ 24시간 자동 재시작(Watchdog)이 백그라운드에서 켜졌습니다."
echo "  ※ SSH 창을 닫아도 계속 돌아갑니다! 종료하려면: bash start_android.sh stop"
echo "  ※ 갤럭시/안드로이드 팁: [배터리 보호 80%] + [절전 제외 앱] 설정을 꼭 켜두세요!"
