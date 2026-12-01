"""Unit tests for the market data module using httpx.MockTransport (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from src.data import (
    MAINNET_BASE_URL,
    TESTNET_BASE_URL,
    BybitAPIError,
    BybitDataFetcher,
    NewsFetcher,
    generate_synthetic_1m_candles,
    generate_synthetic_funding,
    map_interval,
    resample_candles,
)
from src.models import Candle


# ---------------------------------------------------------------------------
# BybitDataFetcher tests
# ---------------------------------------------------------------------------


def test_bybit_urls_and_interval_mapping() -> None:
    mainnet = BybitDataFetcher(testnet=False)
    testnet = BybitDataFetcher(testnet=True)
    try:
        assert mainnet.base_url == MAINNET_BASE_URL
        assert testnet.base_url == TESTNET_BASE_URL
        assert map_interval("1m") == "1"
        assert map_interval("5m") == "5"
        assert map_interval("15m") == "15"
        assert map_interval("1h") == "60"
        assert map_interval("4h") == "240"
        assert map_interval("60") == "60"
        with pytest.raises(ValueError):
            map_interval("7m")
    finally:
        mainnet.close()
        testnet.close()


def test_fetch_klines_pagination_dedup_and_sorting(tmp_path: Path) -> None:
    calls: list[dict[str, str]] = []

    # 5m bars from t=0 to t=1_200_000 (5 bars: 0, 300k, 600k, 900k, 1200k)
    # Page 1 returns newest 3 (1200k, 900k, 600k)
    # Page 2 (end < 600k) returns overlapping 600k plus 300k, 0
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v5/market/kline"
        params = dict(request.url.params)
        calls.append(params)
        assert params["interval"] == "5"
        assert params["category"] == "linear"
        assert params["symbol"] == "BTCUSDT"

        end_val = int(params["end"])
        if end_val >= 1_200_000:
            rows = [
                ["1200000", "42300", "42350", "42280", "42320", "15.5", "650000"],
                ["900000", "42200", "42310", "42190", "42300", "12.0", "500000"],
                ["600000", "42100", "42220", "42080", "42200", "10.0", "420000"],
            ]
        else:
            rows = [
                ["600000", "42100", "42220", "42080", "42200", "10.0", "420000"],  # duplicate overlap
                ["300000", "42050", "42120", "42010", "42100", "8.5", "350000"],
                ["0", "42000", "42060", "41950", "42050", "9.0", "378000"],
            ]

        return httpx.Response(
            200,
            json={
                "retCode": 0,
                "retMsg": "OK",
                "result": {"symbol": "BTCUSDT", "category": "linear", "list": rows},
            },
        )

    transport = httpx.MockTransport(handler)
    with BybitDataFetcher(cache_dir=tmp_path, transport=transport) as fetcher:
        candles = fetcher.fetch_klines(
            symbol="BTCUSDT",
            interval="5m",
            start_ms=0,
            end_ms=1_200_000,
        )

    assert len(calls) == 2
    assert int(calls[1]["end"]) == 599_999
    assert [c.timestamp for c in candles] == [0, 300_000, 600_000, 900_000, 1_200_000]
    assert candles[0].open == 42000.0
    assert candles[-1].close == 42320.0


def test_fetch_funding_history_pagination_and_sorting(tmp_path: Path) -> None:
    t1 = 1_704_067_200_000
    t2 = t1 + 28_800_000
    t3 = t2 + 28_800_000
    calls: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v5/market/funding/history"
        params = dict(request.url.params)
        calls.append(params)
        end_val = int(params["endTime"])
        if end_val >= t3:
            items = [
                {"symbol": "ETHUSDT", "fundingRate": "0.00015", "fundingRateTimestamp": str(t3)},
                {"symbol": "ETHUSDT", "fundingRate": "0.00010", "fundingRateTimestamp": str(t2)},
            ]
        else:
            items = [
                {"symbol": "ETHUSDT", "fundingRate": "-0.00005", "fundingRateTimestamp": str(t1)},
            ]
        return httpx.Response(200, json={"retCode": 0, "retMsg": "OK", "result": {"list": items}})

    with BybitDataFetcher(cache_dir=tmp_path, transport=httpx.MockTransport(handler)) as fetcher:
        history = fetcher.fetch_funding_history("ETHUSDT", start_ms=t1, end_ms=t3)

    assert len(calls) == 2
    assert [r["timestamp_ms"] for r in history] == [t1, t2, t3]
    assert history[0]["funding_rate"] == pytest.approx(-0.00005)
    assert history[2]["funding_rate"] == pytest.approx(0.00015)


def test_fetch_open_interest_parsing_and_sorting(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v5/market/open-interest"
        params = dict(request.url.params)
        assert params["intervalTime"] == "5min"
        assert params["limit"] == "3"
        return httpx.Response(
            200,
            json={
                "retCode": 0,
                "retMsg": "OK",
                "result": {
                    "symbol": "SOLUSDT",
                    "category": "linear",
                    "list": [
                        {"openInterest": "123456.78", "timestamp": "1704070800000"},
                        {"openInterest": "120000.00", "timestamp": "1704067200000"},
                        {"openInterest": "121500.50", "timestamp": "1704069000000"},
                    ],
                },
            },
        )

    with BybitDataFetcher(cache_dir=tmp_path, transport=httpx.MockTransport(handler)) as fetcher:
        oi = fetcher.fetch_open_interest("SOLUSDT", interval_time="5m", limit=3)

    assert [row["timestamp_ms"] for row in oi] == [1704067200000, 1704069000000, 1704070800000]
    assert oi[0]["open_interest"] == pytest.approx(120000.0)
    assert oi[2]["open_interest"] == pytest.approx(123456.78)


def test_bybit_retry_backoff_on_429_and_5xx(tmp_path: Path) -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, text="rate limited")
        if attempts == 2:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(
            200,
            json={
                "retCode": 0,
                "retMsg": "OK",
                "result": {
                    "list": [["60000", "100", "105", "99", "103", "50", "5000"]],
                },
            },
        )

    with BybitDataFetcher(
        cache_dir=tmp_path,
        transport=httpx.MockTransport(handler),
        max_retries=3,
        backoff_base=0.25,
        sleep_fn=sleeps.append,
    ) as fetcher:
        candles = fetcher.fetch_klines("BTCUSDT", "1m", start_ms=60_000, end_ms=120_000)

    assert attempts == 3
    assert sleeps == [1.5, 0.5]
    assert len(candles) == 1
    assert candles[0].close == 103.0


def test_bybit_csv_cache_roundtrip_and_graceful_fallback(tmp_path: Path) -> None:
    sample = [
        Candle(timestamp=60_000, open=101.0, high=104.0, low=100.0, close=103.0, volume=12.0),
        Candle(timestamp=0, open=100.0, high=102.0, low=99.0, close=101.0, volume=10.0),
        Candle(timestamp=60_000, open=101.0, high=104.0, low=100.0, close=103.5, volume=13.0),
    ]

    with BybitDataFetcher(cache_dir=tmp_path) as fetcher:
        assert fetcher.load_candles_csv("BTCUSDT", "1m") == []
        saved_path = fetcher.save_candles_csv("BTCUSDT", "1m", sample)
        assert saved_path == tmp_path / "BTCUSDT_1m.csv"
        loaded = fetcher.load_candles_csv("BTCUSDT", "1m")

    assert [c.timestamp for c in loaded] == [0, 60_000]
    assert loaded[1].close == 103.5

    # Offline error with graceful_fallback=True returns cached candles for klines and [] for OI
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    with BybitDataFetcher(
        cache_dir=tmp_path,
        transport=httpx.MockTransport(failing_handler),
        max_retries=1,
        backoff_base=0.0,
        graceful_fallback=True,
        sleep_fn=lambda _: None,
    ) as fallback_fetcher:
        fallback_candles = fallback_fetcher.fetch_klines("BTCUSDT", "1m", start_ms=0, end_ms=60_000)
        fallback_oi = fallback_fetcher.fetch_open_interest("BTCUSDT")

    assert [c.timestamp for c in fallback_candles] == [0, 60_000]
    assert fallback_oi == []

    # Without graceful_fallback, raises BybitAPIError
    with BybitDataFetcher(
        cache_dir=tmp_path,
        transport=httpx.MockTransport(failing_handler),
        max_retries=0,
        graceful_fallback=False,
    ) as strict_fetcher:
        with pytest.raises(BybitAPIError):
            strict_fetcher.fetch_klines("BTCUSDT", "1m", start_ms=0, end_ms=60_000)


def test_bybit_use_cache_and_retcode_handling(tmp_path: Path) -> None:
    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        if http_calls == 1:
            return httpx.Response(200, json={"retCode": 10006, "retMsg": "Too many visits!"})
        return httpx.Response(
            200,
            json={
                "retCode": 0,
                "retMsg": "OK",
                "result": {
                    "list": [
                        ["60000", "101", "105", "100", "104", "12", "1200"],
                        ["0", "100", "102", "99", "101", "10", "1000"],
                    ]
                },
            },
        )

    with BybitDataFetcher(
        cache_dir=tmp_path,
        transport=httpx.MockTransport(handler),
        max_retries=2,
        backoff_base=0.0,
        sleep_fn=lambda _: None,
    ) as fetcher:
        first = fetcher.fetch_klines("BTCUSDT", "1m", start_ms=0, end_ms=60_000, use_cache=True)
        # Second call should be served from CSV cache without hitting HTTP
        second = fetcher.fetch_klines("BTCUSDT", "1m", start_ms=0, end_ms=60_000, use_cache=True)

    assert http_calls == 2
    assert first == second
    assert len(second) == 2

    # Non-retryable retCode raises immediately
    def bad_param_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"retCode": 10001, "retMsg": "Invalid symbol"})

    with BybitDataFetcher(
        cache_dir=tmp_path,
        transport=httpx.MockTransport(bad_param_handler),
        max_retries=3,
        sleep_fn=lambda _: None,
    ) as err_fetcher:
        with pytest.raises(BybitAPIError, match="10001"):
            err_fetcher.fetch_klines("INVALID", "1m", start_ms=0, end_ms=60_000)


# ---------------------------------------------------------------------------
# NewsFetcher tests
# ---------------------------------------------------------------------------


def test_news_fetcher_cryptopanic_and_ttl_cache() -> None:
    now = [1000.0]
    requests_seen = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests_seen
        requests_seen += 1
        assert "cryptopanic.com" in str(request.url)
        assert request.url.params["auth_token"] == "test-key"
        assert request.url.params["currencies"] == "BTC,ETH"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "Bitcoin breaks resistance", "source": {"title": "CoinDesk"}},
                    {"title": "Ethereum ETF inflows surge", "source": {"title": "The Block"}},
                    {"title": "Bitcoin breaks resistance", "source": {"title": "CoinDesk"}},
                ]
            },
        )

    with NewsFetcher(
        cryptopanic_api_key="test-key",
        ttl_seconds=600.0,
        transport=httpx.MockTransport(handler),
        clock=lambda: now[0],
    ) as fetcher:
        first = fetcher.fetch_headlines(limit=5, currencies=["btc", "eth"])
        now[0] += 300.0  # within 10m TTL
        second = fetcher.fetch_headlines(limit=1, currencies=["ETH", "BTC"])
        now[0] += 301.0  # past TTL (601s total)
        third = fetcher.fetch_headlines(limit=5, currencies=["BTC", "ETH"])

    assert requests_seen == 2
    assert first == [
        "[CoinDesk] Bitcoin breaks resistance",
        "[The Block] Ethereum ETF inflows surge",
    ]
    assert second == ["[CoinDesk] Bitcoin breaks resistance"]
    assert third == first


def test_news_fetcher_rss_parsing_and_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CRYPTOPANIC_API_KEY", raising=False)

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>CoinDesk</title>
        <item><title>BTC Volatility Spikes Ahead of FOMC</title></item>
        <item><title>Solana DeFi TVL Reaches New High</title></item>
      </channel>
    </rss>"""

    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>Cointelegraph</title>
      <entry><title>ETH Staking Ratio Climbs</title></entry>
    </feed>"""

    def rss_handler(request: httpx.Request) -> httpx.Response:
        if "coindesk" in str(request.url):
            return httpx.Response(200, text=rss_xml)
        return httpx.Response(200, text=atom_xml)

    with NewsFetcher(
        rss_urls=["https://coindesk.test/rss", "https://cointelegraph.test/atom"],
        transport=httpx.MockTransport(rss_handler),
    ) as fetcher:
        headlines = fetcher.fetch_headlines(limit=10)

    assert headlines == [
        "BTC Volatility Spikes Ahead of FOMC",
        "Solana DeFi TVL Reaches New High",
        "ETH Staking Ratio Climbs",
    ]

    # Offline / error fallback -> []
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no internet", request=request)

    with NewsFetcher(
        cryptopanic_api_key="bad-key",
        rss_urls=["https://coindesk.test/rss"],
        transport=httpx.MockTransport(offline_handler),
    ) as offline_fetcher:
        assert offline_fetcher.fetch_headlines() == []


# ---------------------------------------------------------------------------
# Synthetic data & resampling tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("regime", ["mixed", "range", "uptrend", "downtrend", "flash_crash"])
def test_synthetic_1m_candles_determinism_and_invariants(regime: str) -> None:
    c1 = generate_synthetic_1m_candles(num_candles=300, start_price=42000.0, regime=regime, seed=123)
    c2 = generate_synthetic_1m_candles(num_candles=300, start_price=42000.0, regime=regime, seed=123)

    assert len(c1) == 300
    assert c1 == c2

    for idx, candle in enumerate(c1):
        assert candle.high >= max(candle.open, candle.close)
        assert candle.low <= min(candle.open, candle.close)
        assert candle.low > 0
        assert candle.volume > 0
        if idx > 0:
            assert candle.timestamp - c1[idx - 1].timestamp == 60_000


def test_synthetic_resampling_1m_5m_15m_1h() -> None:
    start_ms = 1_704_067_200_000  # aligned on exact 1h boundary
    candles_1m = generate_synthetic_1m_candles(
        num_candles=180, start_ms=start_ms, start_price=3000.0, regime="mixed", seed=7
    )

    candles_5m = resample_candles(candles_1m, 5)
    candles_15m = resample_candles(candles_1m, 15)
    candles_1h = resample_candles(candles_1m, 60)

    assert len(candles_5m) == 36
    assert len(candles_15m) == 12
    assert len(candles_1h) == 3

    # Verify OHLCV aggregation invariants from 1m -> 5m -> 1h
    first_hour_1m = candles_1m[:60]
    assert candles_1h[0].timestamp == start_ms
    assert candles_1h[0].open == first_hour_1m[0].open
    assert candles_1h[0].high == max(c.high for c in first_hour_1m)
    assert candles_1h[0].low == min(c.low for c in first_hour_1m)
    assert candles_1h[0].close == first_hour_1m[-1].close
    assert candles_1h[0].volume == pytest.approx(sum(c.volume for c in first_hour_1m), rel=1e-6)

    # Resampling 5m -> 15m -> 1h produces identical OHLCV bars as direct 1m -> 1h
    candles_1h_from_15m = resample_candles(candles_15m, 60)
    assert len(candles_1h_from_15m) == 3
    for direct, chained in zip(candles_1h, candles_1h_from_15m):
        assert direct.timestamp == chained.timestamp
        assert direct.open == chained.open
        assert direct.high == chained.high
        assert direct.low == chained.low
        assert direct.close == chained.close
        assert direct.volume == pytest.approx(chained.volume, rel=1e-6)

    # Incomplete trailing bar test
    partial = generate_synthetic_1m_candles(num_candles=65, start_ms=start_ms, seed=7)
    assert len(resample_candles(partial, 60, drop_incomplete=False)) == 2
    assert len(resample_candles(partial, 60, drop_incomplete=True)) == 1


def test_synthetic_funding_generation() -> None:
    start_ms = 1_704_067_200_000
    end_ms = start_ms + 72 * 3_600_000  # 3 days -> 10 eight-hour intervals inclusive
    candles = generate_synthetic_1m_candles(num_candles=4320, start_ms=start_ms, regime="mixed", seed=99)

    f1 = generate_synthetic_funding(start_ms, end_ms, symbol="BTCUSDT", seed=99, candles_1m=candles)
    f2 = generate_synthetic_funding(start_ms, end_ms, symbol="BTCUSDT", seed=99, candles_1m=candles)

    assert f1 == f2
    assert len(f1) == 10
    for idx, rec in enumerate(f1):
        assert rec["symbol"] == "BTCUSDT"
        assert rec["timestamp_ms"] % (8 * 3_600_000) == 0
        assert -0.002 <= rec["funding_rate"] <= 0.002
        if idx > 0:
            assert rec["timestamp_ms"] - f1[idx - 1]["timestamp_ms"] == 8 * 3_600_000
