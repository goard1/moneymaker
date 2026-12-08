# 엣지 측정 도구 (`python -m src.analysis.edge`)

물타기 사다리는 예측력이 전혀 없는 랜덤워크에서도 승률 99%대를 냅니다. 그래서 승률이나 표본 내 수익률로는 전략에 엣지가 있는지 알 수 없습니다. 이 도구는 파라미터를 바꾸기 전에 엣지를 직접 측정합니다.

## 실행 (거래소 접속이 필요하므로 PC에서)

```bash
python -m src.analysis.edge --config config/settings_sweep_aggressive.yaml --fetch --days 365 --output reports/edge_365d.json
```

1분봉은 `data_cache/`에 캐시되고 펀딩비는 `data_cache/<SYMBOL>_funding.json`으로 저장됩니다. 두 번째부터는 `--csv BTCUSDT=data_cache/BTCUSDT_1m.csv --funding-json BTCUSDT=data_cache/BTCUSDT_funding.json`처럼 오프라인으로 다시 돌릴 수 있습니다. 1년·2종목 기준 백테스트 1회가 수십 초~수 분이며, 귀무모형 백테스트 8회가 추가됩니다(`--skip-null`로 생략 가능).

## 결과 읽는 법

| 항목 | 뜻 | 엣지가 있다는 신호 |
|:--|:--|:--|
| `variance_ratio.whole["60m"].vr` | 5분 수익률의 분산비(1시간 지평). 1 = 랜덤워크 | 1보다 작고 `z` < −2 (평균회귀) |
| `variance_ratio.monthly` | 월별 분산비 | 평균회귀가 일정한지, 특정 달에만 있는지 |
| `signal.sides.LONG.tp_before_drawdown` | D% 역행 전에 TP에 닿을 확률: 신호 / 무작위 진입 / 랜덤워크 이론값 `D/(D+TP)` | `signal` > `random_entry`, `z_signal_vs_random` > 2 |
| `signal.sides.*.mae_quantiles` | L1 진입 후 TP 전 최대 역행폭 분위수 | 사다리 깊이·손절 위치를 정하는 근거 |
| `null_block_1m` | 1분마다 수익률 부호를 무작위로 뒤집은 가격(변동성은 같고 추세·자기상관은 없음)으로 같은 엔진 백테스트 | 실제 손익이 귀무 분포보다 확실히 큼 |
| `null_block_1440m` | 하루 단위로 부호를 뒤집음(하루 안의 구조는 유지, 며칠짜리 추세 방향만 제거) | `1m`과의 차이 = 하루 안 평균회귀의 기여, 실제와의 차이 = 장기 추세 방향(운)의 기여 |
| `ev_decomposition` | 익절(단계별)·부분 상계·청산/서킷브레이커·수수료·펀딩별 손익 | 이익이 어디서 나고 어디로 새는지 |

## 다른 도구

| 명령 | 하는 일 | 자동 실행 |
|:--|:--|:--|
| `python -m src.analysis.edge_search` | 2020~2026 1분봉에서 평균회귀 규칙 204개를 사전등록 기준으로 탐색 (탐색 2020-01~2024-11, 검증 2024-12~2026-11) | `.github/workflows/edge-search.yml` |
| `python -m src.analysis.compare_variants` | 설정 변형(스윕 목표, 부분 상계 단계)을 연도별 실데이터와 방향 무작위 데이터에서 대조 | `.github/workflows/variants.yml` |
| `python -m src.analysis.strategy_search` | 10개 종목 일봉으로 펀딩비 캐리, 추세추종, 종목 간 모멘텀 13개 후보를 사전등록 검증 | `.github/workflows/strategy-search.yml` |

세 워크플로 모두 `claude/**` 브랜치에서 해당 파일이 바뀌면 GitHub Actions가 바이낸스 공개 데이터(data.binance.vision)로 실행하고 결과 JSON을 `reports/`에 커밋합니다. Bybit API는 GitHub 러너에서도 막혀 있습니다. 검증 구간 2024-12~2026-11은 이미 위 규칙군 판정에 썼으므로, 같은 규칙군을 다시 맞추는 데 쓰면 표본 외 검증이 아니게 됩니다.
