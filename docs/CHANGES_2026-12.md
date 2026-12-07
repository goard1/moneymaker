# 2026년 12월 작업 정리 (PR #2)

2026-12-07에 진행한 전체 점검과 수정 내역을 한곳에 정리한 문서입니다. 브랜치는 `claude/project-thread-9fkkc4`, PR은 [#2](https://github.com/goard1/moneymaker/pull/2)입니다.

- 테스트: 102개 → **173개**, 모두 통과
- CI: GitHub Actions에서 Python 3.11과 3.12로 pytest 실행 (`.github/workflows/tests.yml`)
- 백테스트 결과: 12번 통합 전후 숫자가 완전히 같음을 확인 (두 체결 모델, 크로스/격리 마진, 복리 3모드)

---

## 1. 전체 점검에서 나온 15개 항목과 수정

### 실거래 안전 (runner / broker)

| # | 문제 | 수정 |
|---|------|------|
| 1 | `BYBIT_TESTNET=false`인데 `BYBIT_BASE_URL`이 없으면 `--mainnet` 없이도 메인넷으로 실행됨 | 어떤 경로든 메인넷이 되면 `--mainnet` 없이는 실행을 거부 (`resolve_live_network`) |
| 2 | 처음 켤 때 가져온 과거 closed-pnl 기록으로 반대 포지션 부분 상계 주문이 나감 | 이번 실행 중에 실현된 수익만 상계에 사용 (`select_unwind_sources`) |
| 3 | 서킷브레이커 최고 자산과 쿨다운이 재시작하면 사라짐 | `live_state.json`의 `risk_state`에 저장하고 재시작 시 복구. Profit Sweep을 켜면 CB 기준이 wallet_unit (백테스트와 동일) |
| 4 | 저장 상태가 없는 기존 포지션을 무조건 L1로 봄 | 수량으로 마틴 단계를 추정 (`estimate_layers_from_qty`) |
| 10 | 실거래에서 AI가 받는 정보가 백테스트보다 훨씬 적음 | 5m/15m/1h/4h 요약, 포지션 상태, 펀딩비, 변동성 스파이크, 뉴스를 모두 전달 (`src/execution/live_context.py`). 1h/4h는 마감된 봉만 사용 |
| 10+ | API 예산·쿨다운에 걸리면 L3+ 진입이 **무심사 승인**됨 | `fail_safe_on_error`(REJECT)를 따르도록 변경. 예전 동작은 `budget_exhausted_action: APPROVE` |
| 15 | 주문 재시도와 중복 방지가 없음 | 모든 주문에 `orderLinkId`(`mm-` 접두사), GET과 멱등 POST만 지수 백오프로 재시도 (5xx/429/10006/10016), 재시도 중 110072(중복 ID)는 성공 처리. 동기 HTTP는 `asyncio.to_thread`로 이동 |

### 차트 서버 (5)

- `Access-Control-Allow-Origin: *` 제거. 신뢰하는 Origin일 때만 그 Origin을 돌려줌
- Origin은 IP를 실제로 파싱해 판단. `http://10.evil.com`, 공인 172.x/100.x 주소는 차단
- 다른 기기에서 오는 POST에는 토큰 필요. 토큰을 설정하면 원격 `/api/*` 조회에도 필요 (아래 4장 참고)
- `MONEYMAKER_CHART_HOST`로 바인드 주소 변경 가능. 기본값은 기존과 같은 `0.0.0.0`

### 백테스트 신뢰성 (6~9)

- **`backtest.fill_model: conservative`가 새 기본값.** 지정가 진입은 이후 봉이 가격을 관통해야 체결되고, 3분 안에 안 채워지면 취소. 지정가 익절도 관통해야 체결. 예전 방식은 `optimistic`
- 승률에 부분 상계(PARTIAL_UNWIND) 손실 포함
- 입력 봉 간격 자동 감지. 5분봉 데이터는 자기 틱에서 마감, 5분보다 굵은 데이터는 거부
- 리포트에 체결 모델, 진입 주문 수/만료 수, "익절가에 닿았지만 미체결" 횟수 표시. `backtest --fill-model` 플래그 추가

### 표본 외 검증 (11)

- `python -m src.backtest.walk_forward`: 학습 구간에서 프리셋을 고르고 다음 구간에서 평가. 지표 워밍업(`trade_start_ms`) 지원, 표본 내/외 수익률을 나란히 표시

### 문서·설정 (12~13)

- README, STRATEGY_SPEC, RESEARCH_RESULTS 정정: 권장 프리셋은 72시간 보유 제한이 꺼져 있음(`max_hold_hours: 0`), `shadow_mode`는 로그만 제어, 기존 연구 수치는 낙관적 체결·표본 내 검증 결과라는 경고

### 테스트 (14)

- `tests/test_live_loop.py`(가짜 Bybit로 실거래 루프 끝까지), `test_live_safety.py`, `test_chart_server_security.py`, `test_backtest_realism.py`, `test_walk_forward.py`

---

## 2. 제미나이 API 한도: 물타기 심사 1순위

GEMINI_API_KEY를 붙인 상태에서, 30분 주기 regime 점검이 L3+ 물타기 심사에 쓸 한도를 먼저 써버릴 수 있는 문제가 있었습니다. 물타기 심사가 무조건 우선이 되도록 한도를 둘로 나눴습니다.

| 풀 | 용도 | 시간당 | 하루 | 하루 예산 |
|----|------|--------|------|-----------|
| `entry` | L3+ 물타기 심사 | 12 (`max_calls_per_hour`) | 100 (`max_calls_per_day`) | $0.50 (`daily_budget_usd`) |
| `background` | 주기적 regime 점검 | 4 (`background_max_calls_per_hour`) | 48 (`background_max_calls_per_day`) | $0.10 (`background_budget_usd`) |

- 두 풀은 완전히 분리되어 있어서 regime 점검이 아무리 많아도 물타기 심사 한도는 줄지 않습니다.
- 쿨다운(`symbol_cooldown_seconds`, 기본 180초)은 `심볼:방향:L단계` 단위로 걸립니다. 같은 심볼이라도 다른 단계 심사는 막히지 않습니다.
- 일시적 API 오류가 나면 물타기 심사는 한 번 더 시도합니다 (`entry_review_retry: true`).
- 실거래에서는 AI 심사를 따로 받지 않는 L1/L2 진입에만 regime 점검을 붙입니다.

---

## 3. 2차 정리 (코드·화면)

GK가 고른 항목입니다.

| # | 내용 | 결과 |
|---|------|------|
| 1 | 주식 모드 | 제거. 차트는 코인 전용, 검색하면 USDT 자동 부착 |
| 2 | 최적화 버튼 | 바이비트 **실제 1분봉**(기본 7일, 최대 30일)으로만 실행. 예전에는 하루치 합성 랜덤워크로 최적화했음. 데이터 부족(1,440개 미만)이면 합성으로 대체하지 않고 오류. 화면에 데이터 출처·기간·체결 모델 표시 |
| 3 | AI 창 중복 | Grok Desk 채팅 제거, AI 질문 모달 하나로 통합. 오른쪽 패널은 "AI 심사 티켓" |
| 4 | 빠른 심볼 버튼 | 실제 보유 포지션을 따라감 (기본 BTC/XRP) |
| 5 | 시점 버튼 (스트릿/세희/다무스) | 사용 중이라 **유지** |
| 6 | `external/` 폴더 | 제거. README에 출처(GrokDesk, catminal, MIT)만 남김 |
| 7 | APK | `releases/Moneymaker.apk`를 git에서 빼고 `.gitignore`에 추가. 예전 파일은 커밋 `7b1c361` 히스토리에 있음 |
| 8 | 옛 PDF 보고서 | `docs/legacy/Moneymaker_Strategy_Report_v2.7.pdf`로 이동, 경고 문서 `docs/legacy/README.md` 추가 |
| 9 | 안 쓰는 코드 | 엔진 미사용 상수, 코드가 읽지 않는 `timeframes:` 설정 블록, 페이퍼 `net_profit`, 뉴스 `clear_cache`, 미사용 import 정리. 옛 설정 파일에 `timeframes:`가 있어도 그대로 읽힘 |
| 10 | 기본 프리셋 | 러너·최적화·런처·문서 모두 `config/settings_sweep_aggressive.yaml` |
| 11 | 텔레그램 체결 알림 | 아직 필요 없어서 **건너뜀** |
| 12 | 매매 로직 통합 | 아래 참고 |

### 12번: 백테스트·페이퍼·실전 매매 로직 통합

백테스트 엔진과 페이퍼 브로커가 같은 계산을 각자 들고 있었고, 그 사이에 차이가 생겨 있었습니다. 두 개의 공통 모듈로 합쳤습니다.

- `src/core/ledger.py`: 진입/청산 장부, 펀딩비, 격리 청산가(갭 반영), Profit Sweep 지갑(`SweepWallet`, 스윕·블로업 리필·복리 3모드), AI에 넘기는 포지션 상태 요약
- `src/core/fills.py`: 지정가 익절 관통 규칙, 대기 지정가 진입(`PendingEntryBook`), AI 수량 조정 후 재반올림(`apply_gate_result`)

통합하면서 드러난 페이퍼 쪽 차이(모두 수정):

- 스윕 복리가 적용되지 않았음
- 격리 마진 청산을 가격이 갭으로 뚫고 지나가도 청산가 체결로 계산했음
- 지정가 진입·익절이 무조건 즉시 체결됐음 (이제 `fill_model`을 따름)
- AI가 수량을 줄이면 수량 단위로 다시 반올림하지 않았음. **실거래 러너에도 같은 문제가 있어서 같이 수정** (반올림 안 된 수량은 바이비트가 거부)

`tests/test_engine_paper_parity.py`가 같은 캔들로 돌린 백테스트와 페이퍼의 거래 내역(방향·종류·단계·가격·수량)과 최종 자산이 일치하는지 확인합니다.

---

## 4. 차트 토큰 (`MONEYMAKER_CHART_TOKEN`) 사용법

폰 등 다른 기기에서 차트 서버를 쓸 때 필요한 비밀번호 역할입니다.

1. PC에서 차트 서버를 켜기 전에 환경변수를 설정합니다. 길고 추측하기 어려운 값을 쓰세요.
   - Windows (PowerShell): `$env:MONEYMAKER_CHART_TOKEN = "아무도-모를-긴-문자열"`
   - macOS/Linux/Termux: `export MONEYMAKER_CHART_TOKEN="아무도-모를-긴-문자열"`
2. 폰에서 처음 접속할 때 주소 뒤에 `?token=값`을 붙입니다. 예: `http://192.168.0.5:8765/?token=아무도-모를-긴-문자열`
3. 페이지가 토큰을 기억했다가 이후 요청에 `X-Moneymaker-Token` 헤더로 자동으로 붙입니다.

동작 규칙:

- 같은 PC(localhost)에서 접속하면 토큰이 필요 없습니다.
- 토큰을 설정하지 않으면 다른 기기의 조회는 되지만, 주문·설정 변경 같은 POST는 모두 거부됩니다.
- 토큰을 설정하면 다른 기기의 `/api/*` 조회에도 토큰이 필요합니다. 페이지 자체는 열리므로 `?token=`으로 처음 넣을 수 있습니다.
- 바깥 네트워크에 노출하고 싶지 않으면 `MONEYMAKER_CHART_HOST=127.0.0.1`로 PC 안에서만 열 수 있습니다.

---

## 5. 바뀐 기본 동작 요약

| 항목 | 예전 | 지금 |
|------|------|------|
| 기본 설정 파일 | `config/settings.yaml` 등 혼재 | `config/settings_sweep_aggressive.yaml` |
| 백테스트·페이퍼 체결 | 닿으면 체결 (낙관적) | 관통해야 체결, 진입 3분 만료 (`fill_model: conservative`) |
| 예산 초과 시 L3+ 심사 | 무심사 승인 | 거부 (`budget_exhausted_action`으로 변경 가능) |
| AI 한도 | 하나를 regime 점검과 공유 | 물타기 심사(`entry`)와 점검(`background`) 분리 |
| 메인넷 실행 | 일부 경로에서 `--mainnet` 없이 가능 | 항상 `--mainnet` 필요 |
| 차트 CORS | `*` 허용 | 신뢰 Origin만, 원격 POST는 토큰 필요 |
| 최적화 데이터 | 합성 1일 | 바이비트 실제 1분봉 7일(최대 30일) |

---

## 6. 남은 할 일 (GK 직접)

1. **실제 데이터로 재측정.** 이 작업 환경에서는 거래소에 접속할 수 없어서 conservative 체결 기준 1년 백테스트와 워크포워드를 돌리지 못했습니다. 기존 연구 수치(예: BTC 365일 +16.00%)는 낙관적 체결 기준입니다. 로컬에서 실행하세요:
   ```
   python -m src.backtest.walk_forward --fetch --days 365 \
     --config config/settings_sweep_aggressive.yaml \
     --config config/settings_5m_active.yaml
   ```
2. **APK 업로드.** GitHub Releases 생성이 이 세션 권한으로 막혀 있습니다. 커밋 `7b1c361`에서 `releases/Moneymaker.apk`를 꺼내 Releases에 올리거나, 새로 빌드해서 올려주세요.
3. **PR #2 검토 후 병합.**
