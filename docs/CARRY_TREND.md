# 캐리 + 추세 혼합 봇 (`src/carry_trend`)

물타기 봇과 별개인 일봉 포트폴리오 봇입니다. 후보 13개를 사전등록 방식으로 검증한 결과(`src/analysis/strategy_search.py`)에서 통과한 두 수익원을 50:50으로 섞습니다.

| 슬리브 | 내용 |
|:--|:--|
| 캐리 (50%) | BTC 현물 매수 + BTCUSDT 무기한 같은 수량 매도. 가격 위험을 상쇄하고 펀딩비를 받습니다 |
| 추세 (50%) | 10개 무기한(BTC, ETH, XRP, SOL, BNB, DOGE, ADA, LTC, LINK, TRX) 각각 지난 60일 수익률이 플러스면 롱, 아니면 현금. 종목별 연 40% 변동성 목표, 종목당 최대 2배 |

매일 UTC 00:05(한국 09:05)에 전날 일봉 종가 기준으로 목표 비중을 계산하고, 차이가 자본의 1% 이상인 것만 시장가로 맞춥니다. 레버리지 기본값은 2배이며 두 슬리브에 똑같이 곱합니다.

## 봇 자체 주문 로직 백테스트 (바이낸스 일봉 2020-01 ~ 2026-11, 수수료·펀딩 포함)

| 레버리지 | 전체 연수익 | 최대낙폭 | 2020~2024-11 | 2024-12~2026-11 (검증) | 연도별 |
|:-:|:-:|:-:|:-:|:-:|:--|
| 1배 | +21.7% | 14.8% | +28.3% | +6.9% (MDD 9.4%) | 2021 +70%, 2022 −9%, 2025 +8% |
| 2배 | +42.8% | 28.7% | +57.1% | +12.8% (MDD 18.0%) | 2021 +158%, 2022 −18%, 2025 +15% |
| 3배 | +65.3% | 41.6% | +90.3% | +16.9% (MDD 26.1%) | 2021 +295%, 2022 −27%, 2025 +21% |

일봉 종가 기준이라 장중 낙폭은 이보다 큽니다. 재현: `python -m src.carry_trend.runner backtest --leverage 2` (GitHub Actions `carry-trend-backtest.yml`).

## 실행

```bash
# 1) 페이퍼 트레이딩: 상태는 data/carry_trend_paper.json, 매일 00:05 UTC 반복
python -m src.carry_trend.runner paper --capital 10000 --loop

# 2) 실거래 계좌로 주문만 계산해서 출력 (주문 안 보냄)
python -m src.carry_trend.runner live --dry-run

# 3) 테스트넷 주문 (BYBIT_TESTNET=true 또는 BYBIT_BASE_URL=testnet)
python -m src.carry_trend.runner live --loop

# 4) 실거래 (메인넷은 --mainnet 없이는 거부)
python -m src.carry_trend.runner live --mainnet --loop
```

옵션: `--leverage 1|2|3`, `--lookback 20|60` (검증된 값만 쓰세요). 텔레그램이 설정돼 있으면(`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) 매일 결과를 보냅니다.

## 실거래 전 확인 사항
- **물타기 봇과 다른 Bybit 서브계정**을 쓰세요. 이 봇은 원웨이 모드(positionIdx 0)로 무기한 포지션을 잡고 현물 BTC를 보유합니다. 헤지 모드 포지션이 있는 계정에서는 시작을 거부합니다.
- 통합거래계정(UTA)이어야 합니다. 2배에서는 자본 전부가 현물 BTC로 들어가고, 무기한 증거금은 그 BTC를 담보로 씁니다.
- API 키에는 현물·파생 거래 권한만 주고 출금 권한은 빼세요.
- 페이퍼로 최소 몇 주 돌려 주문·손익이 백테스트와 같은 방향인지 확인한 뒤 실거래로 넘어가세요.
