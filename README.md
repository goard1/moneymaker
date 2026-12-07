# Moneymaker

**Adaptive Hedge-Martingale trading bot for Bybit USDT perpetuals, with an AI review gate.**

[English](#english) · [한국어](#한국어)

> ⚠️ **Risk warning.** This is an experimental trading bot built on a martingale (averaging-down) strategy with leverage. Martingale strategies can lose a large part of an account quickly. Backtest results do not guarantee future returns. Start with paper trading or Bybit Demo, and only trade real money you can afford to lose. Nothing in this repository is financial advice.

---

## English

### What it is

Moneymaker is a Python trading bot for **Bybit V5 USDT perpetual futures** (BTCUSDT, ETHUSDT, SOLUSDT) in **hedge mode**, where long and short positions run independently.

It combines two parts:

- **A rule-based core engine** that handles entries, capped martingale scaling, take-profit and risk limits.
- **An AI review gate** that can veto high-risk entries. It works with Google Gemini (free tier), OpenAI or Claude, or a free local quant model that needs no API key.

### How the strategy works

- **Market regime filter (1h):** EMA(20/50) and ADX(14) classify the market as RANGE, UPTREND or DOWNTREND. Counter-trend new entries and averaging-down are blocked.
- **First entry (5m):** mean-reversion entries when price stretches 1 × ATR away from EMA(20) with RSI(14) at an extreme. Limit (maker) orders are used first.
- **Capped martingale:** up to 6 layers with a 1.5× size multiplier and widening ATR-based spacing. Layer 3 and above require a 5m reversal candle **and** AI approval.
- **Layered take-profit:** light layers take a fixed maker take-profit, layer 3 targets a small fixed profit, and heavy layers exit at breakeven plus fees and funding.
- **Hedge partial unwind:** when the opposite side reaches layer 3 or deeper, 60% of realized profit is used to shrink it.
- **Rule-based risk controls (no AI involved):**
  - per-symbol margin cap and account leverage cap
  - optional maximum holding time (`max_hold_hours`, 72h in `settings.yaml`; **disabled (`0`) in the default `settings_sweep_aggressive.yaml` and in `settings_5m_active.yaml`**). When it fires, the leg is closed at market.
  - account circuit breaker at −20% unrealized loss, which closes everything and pauses trading for 6 hours

The AI gate fails safe: on a timeout, API error, unreadable answer or an exhausted API budget, the high-risk entry is skipped (`fail_safe_on_error`, `budget_exhausted_action`). An AI `REJECT` always blocks the entry; `shadow_mode` only controls whether rejected entries are logged for later what-if analysis.

Full details are in [STRATEGY_SPEC.md](STRATEGY_SPEC.md) (Korean).

### Features

- Paper trading, **Bybit Demo**, **Bybit Testnet** and **Bybit Mainnet**. Mainnet needs the explicit `--mainnet` flag: the runner refuses to start whenever the settings would end on mainnet without it.
- Backtest engine with 1-minute fill simulation, fees, funding and liquidation, plus an Optuna parameter optimizer.
- Local chart dashboard in the browser: trendlines, key levels, daily PnL and trade log viewer.
- Mobile monitor page and Telegram notifications. The chart server is read-only for other devices on your network; to allow actions (reset, AI ask, optimize) from another device, set `MONEYMAKER_CHART_TOKEN` and open the page with `?token=...`. Set `MONEYMAKER_CHART_HOST=127.0.0.1` to keep it local-only.
- AI cost report and live PnL report.
- One-click Windows scripts and a single-file `Moneymaker.exe` build.
- Android: a standalone APK with a 24/7 foreground service, plus a Termux/SSH watchdog script.

### Backtest snapshot

These are one-year backtests (2025-12-01 → 2026-12-01) on real OKX USDT-perpetual candles. Over that period BTC fell about 29%. The test started with $10,000 and includes maker/taker fees and funding.

| Preset | 1Y return | Max drawdown | Win rate |
| :--- | :---: | :---: | :---: |
| **Profit Sweep Aggressive (default, `settings_sweep_aggressive.yaml`)**, BTC only, $1,000 isolated seed, return on the $10,000 reserve | +16.00% | 12.52% | n/a |
| Sweet Spot (`settings_5m_active.yaml`) | +12.88% | 23.37% | 99.61% |
| Aggressive (`5m-C`) | +16.03% | 23.18% | 99.47% |

> **Read these numbers with care.** They were produced before the fill-model fix: every maker entry and take-profit was assumed to fill on touch, the win rate left out hedge-unwind losses, ETH/SOL ran on 5m data with a one-bar fill delay, the "AI" was the offline mock reviewer, and parameters were chosen on the same year they are scored on (in-sample). The backtester now defaults to `backtest.fill_model: conservative`. Re-check any preset with the walk-forward tool before trusting it:
>
> ```bash
> python -m src.backtest.walk_forward --config config/settings_sweep_aggressive.yaml --config config/settings_5m_active.yaml --fetch --days 365 --train-days 90 --test-days 30
> ```

A drawdown above 20% and a very high win rate are typical of martingale systems: many small wins, occasional deep losses. See [RESEARCH_RESULTS.md](RESEARCH_RESULTS.md) for the full comparison with other strategies, and [docs/legacy/](docs/legacy/) for the older v2.7 PDF report (made with the legacy optimistic fill model).

### Quick start (Windows)

1. Install Python 3.11 or newer.
2. Double-click `1_setup.bat`. It creates a virtual environment, installs packages and creates `.env`.
3. Open `.env` and fill in your Bybit API key and secret. Use a **Demo** or **Testnet** key first. Optionally add a free Gemini key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey), or set `MONEYMAKER_AI_MODE=local`.
4. Run one of these:
   - `2_run_paper.bat`: local paper trading
   - `3_run_bybit_virtual.bat`: Bybit Demo / Testnet
   - `4_open_chart.bat`: chart dashboard
   - `5_ai_cost_report.bat` / `6_pnl_report.bat`: reports

Or run the all-in-one launcher:

```bash
python -m src.launcher
```

### Configuration

| File | Purpose |
| :--- | :--- |
| `.env` | API keys, network (Demo / Testnet / Mainnet) and AI provider. Never commit this file. |
| `config/settings_sweep_aggressive.yaml` | **Default preset** (launcher, `.bat` scripts, CLI, chart optimizer): high-risk isolated seed + profit sweep |
| `config/settings_5m_active.yaml` | Lower-leverage Sweet Spot preset |
| `config/settings.yaml` | Base settings |

### Project layout

```
src/core/        indicators, market structure, strategy, risk,
                 ledger (position/funding/sweep accounting) and fills,
                 shared by the backtest engine and the paper broker
src/ai/          AI review gate and providers (Gemini, OpenAI, Claude, local)
src/execution/   Bybit and paper brokers, runner, chart server, Telegram
src/backtest/    backtest engine, optimizer, reports
src/data/        Bybit data and news fetchers
web/             chart dashboard and mobile monitor
android_app/     Android app (Chaquopy)
tests/           pytest suite
```

### Tests

```bash
pip install -e ".[dev]"
pytest
```

---

## 한국어

### 소개

Moneymaker는 **Bybit V5 USDT 무기한 선물**(BTCUSDT, ETHUSDT, SOLUSDT)을 거래하는 Python 자동매매 봇입니다. 롱과 숏 포지션을 따로 운영하는 **헷지 모드**로 동작합니다.

두 부분으로 구성됩니다.

- **룰 기반 코어 엔진:** 진입, 상한이 있는 물타기(마틴게일), 익절, 리스크 관리를 담당합니다.
- **AI 검토 게이트:** 위험도가 높은 진입을 거부할 수 있습니다. Google Gemini(무료), OpenAI, Claude 중 하나를 쓰거나, API 키 없이 쓰는 무료 로컬 정량 모델을 고를 수 있습니다.

> ⚠️ **투자 위험 고지:** 레버리지를 쓰는 마틴게일(물타기) 기반의 실험적 매매 봇입니다. 마틴게일 전략은 짧은 기간에 계좌의 큰 부분을 잃을 수 있습니다. 백테스트 결과는 미래 수익을 보장하지 않습니다. 반드시 페이퍼 트레이딩이나 Bybit 데모로 먼저 검증하고, 실거래에는 잃어도 괜찮은 금액만 쓰세요. 이 저장소의 어떤 내용도 투자 권유가 아닙니다.

### 전략 개요

- **장세 필터(1시간봉):** EMA(20/50)와 ADX(14)로 횡보, 상승 추세, 하락 추세를 판정합니다. 추세 반대 방향의 신규 진입과 물타기는 차단합니다.
- **1차 진입(5분봉):** 가격이 EMA(20)에서 ATR의 1배 이상 벌어지고 RSI(14)가 과매수·과매도 구간일 때 평균회귀 진입을 합니다. 지정가(메이커) 주문을 먼저 씁니다.
- **상한 있는 물타기:** 최대 6단, 수량 배수는 1.5배이고 단계가 깊어질수록 ATR 기반 간격이 넓어집니다. 3단부터는 5분봉 반전 확인과 **AI 승인**이 모두 필요합니다.
- **단계별 익절:** 가벼운 단계는 지정가 고정 익절, 3단은 소폭 고정 익절, 무거운 단계는 수수료와 펀딩비를 더한 본절 근처에서 탈출합니다.
- **헷지 부분 상계:** 반대쪽 포지션이 3단 이상이면, 실현 수익의 60%로 반대쪽 수량을 줄입니다.
- **룰 기반 리스크 방어(AI 개입 없음):**
  - 종목별 증거금 상한과 계좌 전체 레버리지 상한
  - 선택형 최대 보유 시간(`max_hold_hours`, `settings.yaml`은 72시간, **기본 프리셋 `settings_sweep_aggressive.yaml`과 `settings_5m_active.yaml`은 `0`으로 꺼져 있음**). 발동하면 해당 포지션을 시장가로 정리합니다.
  - 계좌 미실현 손실 −20%에서 서킷브레이커 발동. 전 포지션을 정리하고 6시간 동안 매매를 멈춥니다.

AI 응답이 시간 초과되거나, API 오류가 나거나, 응답을 해석할 수 없거나, API 예산이 바닥나면 고위험 진입은 자동으로 건너뜁니다(`fail_safe_on_error`, `budget_exhausted_action`). AI의 `REJECT`는 항상 진입을 막습니다. `shadow_mode`는 거부된 진입을 나중에 검증하려고 기록할지만 정하는 설정입니다.

자세한 규칙은 [STRATEGY_SPEC.md](STRATEGY_SPEC.md)에 있습니다.

### 주요 기능

- 로컬 페이퍼 트레이딩, **Bybit 데모**, **Bybit 테스트넷**, **Bybit 메인넷(실거래)** 지원. 메인넷은 `--mainnet` 플래그가 반드시 필요합니다. 설정이 어떤 경로로든 메인넷으로 이어지는데 플래그가 없으면 실행을 거부합니다.
- 1분봉 체결, 수수료, 펀딩비, 청산을 반영하는 백테스트 엔진과 Optuna 파라미터 최적화.
- 브라우저 차트 대시보드: 추세선, 핵심 가격대, 일별 손익, 거래 로그 뷰어.
- 모바일 모니터 페이지와 텔레그램 알림. 같은 네트워크의 다른 기기에서는 차트 서버를 읽기만 할 수 있습니다. 다른 기기에서 기록 초기화, AI 질문, 최적화를 쓰려면 `MONEYMAKER_CHART_TOKEN`을 설정하고 페이지를 `?token=...`으로 여세요. `MONEYMAKER_CHART_HOST=127.0.0.1`로 두면 이 PC에서만 열립니다.
- AI 사용 비용 리포트와 실거래 손익 리포트.
- 윈도우 원클릭 실행 스크립트와 단일 실행파일 `Moneymaker.exe` 빌드.
- 안드로이드: 24시간 포그라운드 서비스로 도는 단독 실행 APK와 Termux/SSH용 감시 스크립트.

### 백테스트 요약

2025-12-01부터 2026-12-01까지 1년 동안의 OKX USDT 무기한 선물 실제 캔들로 검증했습니다. 이 기간 BTC는 약 29% 하락했습니다. 시작 자금은 $10,000이고 메이커·테이커 수수료와 펀딩비를 반영했습니다.

| 프리셋 | 1년 수익률 | 최대 낙폭(MDD) | 승률 |
| :--- | :---: | :---: | :---: |
| **Profit Sweep 공격형(기본값, `settings_sweep_aggressive.yaml`)**, BTC 단독, $1,000 격리 시드, $10,000 예비금 대비 수익률 | +16.00% | 12.52% | - |
| 스윗 스팟(`settings_5m_active.yaml`) | +12.88% | 23.37% | 99.61% |
| 공격형(`5m-C`) | +16.03% | 23.18% | 99.47% |

> **이 수치는 주의해서 보세요.** 체결 모델을 고치기 전에 나온 결과입니다. 지정가 진입과 익절이 가격에 닿기만 하면 체결된다고 가정했고, 승률에는 헷지 상계 손실이 빠져 있었고, ETH/SOL은 5분봉 데이터로 한 봉 늦게 체결됐고, "AI"는 오프라인 Mock 리뷰어였고, 파라미터를 평가 기간과 같은 1년 데이터로 골랐습니다(표본 내 검증). 지금 백테스터는 기본값이 `backtest.fill_model: conservative`입니다. 프리셋을 믿기 전에 워크포워드 도구로 다시 확인하세요.
>
> ```bash
> python -m src.backtest.walk_forward --config config/settings_sweep_aggressive.yaml --config config/settings_5m_active.yaml --fetch --days 365 --train-days 90 --test-days 30
> ```

최대 낙폭이 20%를 넘고 승률이 매우 높은 것은 마틴게일 전략의 전형적인 모습입니다. 작은 수익이 자주 나고, 가끔 큰 손실이 납니다. 다른 전략과의 전체 비교는 [RESEARCH_RESULTS.md](RESEARCH_RESULTS.md), 예전 v2.7 PDF 리포트(구버전 낙관적 체결 기준)는 [docs/legacy/](docs/legacy/)에 있습니다.

2026년 12월 점검·수정 내역은 [docs/CHANGES_2026-12.md](docs/CHANGES_2026-12.md)에 정리되어 있습니다.

### 빠른 시작(윈도우)

1. Python 3.11 이상을 설치합니다.
2. `1_setup.bat`을 더블클릭합니다. 가상환경을 만들고 패키지를 설치한 뒤 `.env` 파일을 만듭니다.
3. `.env`를 열어 Bybit API 키와 시크릿을 입력합니다. 처음에는 꼭 **데모**나 **테스트넷** 키를 쓰세요. [aistudio.google.com/apikey](https://aistudio.google.com/apikey)에서 무료 Gemini 키를 받아 넣거나, `MONEYMAKER_AI_MODE=local`로 키 없이 쓸 수도 있습니다.
4. 원하는 스크립트를 실행합니다.
   - `2_run_paper.bat`: 로컬 페이퍼 트레이딩
   - `3_run_bybit_virtual.bat`: Bybit 데모 / 테스트넷
   - `4_open_chart.bat`: 차트 대시보드
   - `5_ai_cost_report.bat` / `6_pnl_report.bat`: 리포트

통합 런처로 실행할 수도 있습니다.

```bash
python -m src.launcher
```

### 설정 파일

| 파일 | 용도 |
| :--- | :--- |
| `.env` | API 키, 네트워크(데모/테스트넷/메인넷), AI 제공자. 절대 커밋하지 마세요. |
| `config/settings_sweep_aggressive.yaml` | **기본 프리셋**(런처, `.bat`, CLI, 차트 최적화 공통): 고위험 격리 시드 + 수익 스윕 |
| `config/settings_5m_active.yaml` | 스윗 스팟 저배율 프리셋 |
| `config/settings.yaml` | 기본 설정 |

### 폴더 구조

```
src/core/        지표, 시장 구조, 전략, 리스크,
                 장부(포지션·펀딩·스윕 계산)와 체결 규칙 —
                 백테스트 엔진과 페이퍼 브로커가 같은 코드를 공유
src/ai/          AI 검토 게이트와 제공자(Gemini, OpenAI, Claude, 로컬)
src/execution/   Bybit·페이퍼 브로커, 실행기, 차트 서버, 텔레그램
src/backtest/    백테스트 엔진, 최적화, 리포트
src/data/        Bybit 데이터·뉴스 수집
web/             차트 대시보드와 모바일 모니터
android_app/     안드로이드 앱(Chaquopy)
tests/           pytest 테스트
```

### 테스트

```bash
pip install -e ".[dev]"
pytest
```

---

### Android APK / 안드로이드 APK

APK files are no longer stored in git. Build it from `android_app/` and attach it to a GitHub Release. The last APK that was in the repository (built before the safety fixes) is still in the git history at `releases/Moneymaker.apk` in commit `7b1c361`.

APK 파일은 더 이상 git에 넣지 않습니다. `android_app/`에서 빌드한 뒤 GitHub Release에 첨부하세요. 예전에 저장소에 있던 APK(안전 수정 이전 빌드)는 커밋 `7b1c361`의 `releases/Moneymaker.apk`로 git 기록에 남아 있습니다.

### Acknowledgements / 참고한 프로젝트

The AI desk's multi-seat review and veto pipeline (`src/ai/desk.py`) was inspired by [GrokDesk](https://github.com/GrokDesk/grokdesk) and [catminal](https://github.com/rgkdegen/catminal) (both MIT). Their source is no longer bundled in this repository.

AI 데스크의 다중 심사·거부 구조(`src/ai/desk.py`)는 GrokDesk와 catminal(둘 다 MIT)을 참고했습니다. 원본 코드는 더 이상 저장소에 포함하지 않습니다.
