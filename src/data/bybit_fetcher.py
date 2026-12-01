"""Bybit V5 public REST market data client with pagination, backoff, and CSV caching."""

from __future__ import annotations

import csv
import logging
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from src.models import Candle

logger = logging.getLogger(__name__)

MAINNET_BASE_URL = "https://api.bybit.com"
TESTNET_BASE_URL = "https://api-testnet.bybit.com"

INTERVAL_MAP: dict[str, str] = {
    "1m": "1",
    "3m": "3",
    "5m": "5",
    "15m": "15",
    "30m": "30",
    "1h": "60",
    "2h": "120",
    "4h": "240",
    "6h": "360",
    "12h": "720",
    "1d": "D",
    "1w": "W",
    "1M": "M",
}

RAW_BYBIT_INTERVALS: set[str] = set(INTERVAL_MAP.values())

INTERVAL_MS_MAP: dict[str, int] = {
    "1m": 60_000,
    "1": 60_000,
    "3m": 180_000,
    "3": 180_000,
    "5m": 300_000,
    "5": 300_000,
    "15m": 900_000,
    "15": 900_000,
    "30m": 1_800_000,
    "30": 1_800_000,
    "1h": 3_600_000,
    "60": 3_600_000,
    "2h": 7_200_000,
    "120": 7_200_000,
    "4h": 14_400_000,
    "240": 14_400_000,
    "6h": 21_600_000,
    "360": 21_600_000,
    "12h": 43_200_000,
    "720": 43_200_000,
    "1d": 86_400_000,
    "D": 86_400_000,
    "1w": 604_800_000,
    "W": 604_800_000,
    "1M": 2_592_000_000,
    "M": 2_592_000_000,
}

OI_INTERVAL_MAP: dict[str, str] = {
    "5m": "5min",
    "5min": "5min",
    "15m": "15min",
    "15min": "15min",
    "30m": "30min",
    "30min": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}

RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}
RETRYABLE_BYBIT_RETCODES = {10006, 10016}


class BybitAPIError(RuntimeError):
    """Raised when Bybit V5 API returns an error or retries are exhausted."""


def map_interval(interval: str) -> str:
    """Convert human-readable interval (e.g. '5m', '1h') to Bybit V5 interval code."""
    if interval in INTERVAL_MAP:
        return INTERVAL_MAP[interval]
    if interval in RAW_BYBIT_INTERVALS:
        return interval
    raise ValueError(f"Unsupported Bybit kline interval: {interval!r}")


def interval_to_ms(interval: str) -> int:
    """Return interval duration in milliseconds."""
    if interval in INTERVAL_MS_MAP:
        return INTERVAL_MS_MAP[interval]
    raise ValueError(f"Unsupported Bybit kline interval: {interval!r}")


def map_oi_interval(interval_time: str) -> str:
    """Convert open interest interval to Bybit V5 `intervalTime` parameter."""
    if interval_time in OI_INTERVAL_MAP:
        return OI_INTERVAL_MAP[interval_time]
    raise ValueError(f"Unsupported Bybit open-interest interval: {interval_time!r}")


class BybitDataFetcher:
    """Client for Bybit V5 public market REST endpoints with retry and CSV caching."""

    def __init__(
        self,
        testnet: bool = False,
        base_url: str | None = None,
        cache_dir: str | Path = "data_cache",
        timeout: float = 10.0,
        max_retries: int = 4,
        backoff_base: float = 0.5,
        graceful_fallback: bool = False,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_base = base_url.rstrip("/") if base_url else (
            TESTNET_BASE_URL if testnet else MAINNET_BASE_URL
        )
        self.base_url = resolved_base
        self.testnet = testnet
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.graceful_fallback = graceful_fallback
        self.sleep_fn = sleep_fn

        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            client_kwargs: dict[str, Any] = {
                "base_url": self.base_url,
                "timeout": self.timeout,
            }
            if transport is not None:
                client_kwargs["transport"] = transport
            self._client = httpx.Client(**client_kwargs)

    def __enter__(self) -> "BybitDataFetcher":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _request_json(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        """Execute GET request with exponential backoff on HTTP 429/5xx and transient errors."""
        last_error: Exception | None = None
        attempts = self.max_retries + 1

        for attempt in range(attempts):
            try:
                response = self._client.get(endpoint, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    delay = self.backoff_base * (2**attempt)
                    logger.warning(
                        "Bybit request %s failed (%s); retrying in %.2fs (%d/%d)",
                        endpoint,
                        exc,
                        delay,
                        attempt + 1,
                        self.max_retries,
                    )
                    self.sleep_fn(delay)
                    continue
                raise BybitAPIError(f"Bybit request {endpoint} failed after {attempts} attempts: {exc}") from exc

            if response.status_code in RETRYABLE_HTTP_STATUS:
                last_error = BybitAPIError(
                    f"HTTP {response.status_code} from Bybit {endpoint}: {response.text[:200]}"
                )
                if attempt < self.max_retries:
                    delay = self.backoff_base * (2**attempt)
                    retry_after = response.headers.get("Retry-After")
                    if retry_after is not None:
                        try:
                            delay = max(delay, min(float(retry_after), 30.0))
                        except ValueError:
                            pass
                    logger.warning(
                        "Bybit HTTP %d on %s; backing off %.2fs (%d/%d)",
                        response.status_code,
                        endpoint,
                        delay,
                        attempt + 1,
                        self.max_retries,
                    )
                    self.sleep_fn(delay)
                    continue
                raise last_error

            if response.status_code >= 400:
                raise BybitAPIError(
                    f"Bybit HTTP {response.status_code} on {endpoint}: {response.text[:200]}"
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise BybitAPIError(f"Invalid JSON from Bybit {endpoint}: {exc}") from exc

            ret_code = payload.get("retCode", 0)
            if ret_code != 0:
                ret_msg = payload.get("retMsg", "Unknown error")
                if ret_code in RETRYABLE_BYBIT_RETCODES and attempt < self.max_retries:
                    delay = self.backoff_base * (2**attempt)
                    logger.warning(
                        "Bybit retCode=%s (%s) on %s; retrying in %.2fs",
                        ret_code,
                        ret_msg,
                        endpoint,
                        delay,
                    )
                    self.sleep_fn(delay)
                    continue
                raise BybitAPIError(f"Bybit API error retCode={ret_code} retMsg={ret_msg}")

            return payload

        raise BybitAPIError(f"Bybit request {endpoint} failed: {last_error}")

    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        category: str = "linear",
        limit: int = 1000,
        use_cache: bool = False,
        fallback_to_cache: bool | None = None,
    ) -> list[Candle]:
        """Fetch historical OHLCV candles from `/v5/market/kline`.

        Handles Bybit interval mapping, reverse-chronological pagination,
        deduplication, and ascending timestamp sorting.
        """
        if start_ms > end_ms:
            raise ValueError(f"start_ms ({start_ms}) must be <= end_ms ({end_ms})")

        bybit_interval = map_interval(interval)
        step_ms = interval_to_ms(interval)
        page_limit = max(1, min(limit, 1000))
        allow_fallback = self.graceful_fallback if fallback_to_cache is None else fallback_to_cache

        cached: list[Candle] = []
        if use_cache or allow_fallback:
            cached = self.load_candles_csv(symbol, interval)

        if use_cache and cached:
            if cached[0].timestamp <= start_ms and cached[-1].timestamp >= (end_ms - step_ms):
                return [c for c in cached if start_ms <= c.timestamp <= end_ms]

        by_ts: dict[int, Candle] = {}
        current_end = end_ms
        prev_oldest: int | None = None

        try:
            while current_end >= start_ms:
                params = {
                    "category": category,
                    "symbol": symbol,
                    "interval": bybit_interval,
                    "start": start_ms,
                    "end": current_end,
                    "limit": page_limit,
                }
                payload = self._request_json("/v5/market/kline", params=params)
                raw_list = payload.get("result", {}).get("list") or []
                if not raw_list:
                    break

                batch_oldest: int | None = None
                for row in raw_list:
                    ts = int(row[0])
                    if batch_oldest is None or ts < batch_oldest:
                        batch_oldest = ts
                    if start_ms <= ts <= end_ms:
                        by_ts[ts] = Candle(
                            timestamp=ts,
                            open=float(row[1]),
                            high=float(row[2]),
                            low=float(row[3]),
                            close=float(row[4]),
                            volume=float(row[5]),
                        )

                if batch_oldest is None or batch_oldest <= start_ms:
                    break
                if prev_oldest is not None and batch_oldest >= prev_oldest:
                    break
                prev_oldest = batch_oldest
                current_end = batch_oldest - 1
        except BybitAPIError as exc:
            if allow_fallback:
                logger.warning(
                    "Falling back to cached candles for %s %s due to API error: %s",
                    symbol,
                    interval,
                    exc,
                )
                return [c for c in cached if start_ms <= c.timestamp <= end_ms]
            raise

        candles = [by_ts[ts] for ts in sorted(by_ts)]

        if use_cache and candles:
            merged = {c.timestamp: c for c in cached}
            for c in candles:
                merged[c.timestamp] = c
            self.save_candles_csv(symbol, interval, [merged[ts] for ts in sorted(merged)])

        return candles

    def fetch_funding_history(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        category: str = "linear",
        limit: int = 200,
        graceful_fallback: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch historical funding rates from `/v5/market/funding/history` sorted ascending."""
        if start_ms > end_ms:
            raise ValueError(f"start_ms ({start_ms}) must be <= end_ms ({end_ms})")

        page_limit = max(1, min(limit, 200))
        allow_fallback = self.graceful_fallback if graceful_fallback is None else graceful_fallback
        by_ts: dict[int, dict[str, Any]] = {}
        current_end = end_ms
        prev_oldest: int | None = None

        try:
            while current_end >= start_ms:
                params = {
                    "category": category,
                    "symbol": symbol,
                    "startTime": start_ms,
                    "endTime": current_end,
                    "limit": page_limit,
                }
                payload = self._request_json("/v5/market/funding/history", params=params)
                raw_list = payload.get("result", {}).get("list") or []
                if not raw_list:
                    break

                batch_oldest: int | None = None
                for item in raw_list:
                    ts = int(item["fundingRateTimestamp"])
                    if batch_oldest is None or ts < batch_oldest:
                        batch_oldest = ts
                    if start_ms <= ts <= end_ms:
                        by_ts[ts] = {
                            "symbol": str(item.get("symbol", symbol)),
                            "timestamp_ms": ts,
                            "funding_rate": float(item["fundingRate"]),
                        }

                if batch_oldest is None or batch_oldest <= start_ms:
                    break
                if prev_oldest is not None and batch_oldest >= prev_oldest:
                    break
                prev_oldest = batch_oldest
                current_end = batch_oldest - 1
        except BybitAPIError as exc:
            if allow_fallback:
                logger.warning("Funding history fallback to [] for %s: %s", symbol, exc)
                return []
            raise

        return [by_ts[ts] for ts in sorted(by_ts)]

    def fetch_open_interest(
        self,
        symbol: str,
        interval_time: str = "1h",
        limit: int = 24,
        category: str = "linear",
        start_ms: int | None = None,
        end_ms: int | None = None,
        graceful_fallback: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch open interest snapshots from `/v5/market/open-interest` sorted ascending."""
        oi_interval = map_oi_interval(interval_time)
        page_limit = max(1, min(limit, 200))
        allow_fallback = self.graceful_fallback if graceful_fallback is None else graceful_fallback

        params: dict[str, Any] = {
            "category": category,
            "symbol": symbol,
            "intervalTime": oi_interval,
            "limit": page_limit,
        }
        if start_ms is not None:
            params["startTime"] = start_ms
        if end_ms is not None:
            params["endTime"] = end_ms

        try:
            payload = self._request_json("/v5/market/open-interest", params=params)
        except BybitAPIError as exc:
            if allow_fallback:
                logger.warning("Open interest fallback to [] for %s: %s", symbol, exc)
                return []
            raise

        raw_list = payload.get("result", {}).get("list") or []
        by_ts: dict[int, dict[str, Any]] = {}
        for item in raw_list:
            ts = int(item["timestamp"])
            by_ts[ts] = {
                "symbol": symbol,
                "timestamp_ms": ts,
                "open_interest": float(item["openInterest"]),
            }

        return [by_ts[ts] for ts in sorted(by_ts)]

    def cache_path(self, symbol: str, interval: str) -> Path:
        """Return default CSV cache path under `cache_dir`."""
        safe_symbol = symbol.replace("/", "_")
        return self.cache_dir / f"{safe_symbol}_{interval}.csv"

    def save_candles_csv(
        self,
        symbol: str,
        interval: str,
        candles: list[Candle],
        path: str | Path | None = None,
    ) -> Path:
        """Persist candles to CSV sorted ascending and deduplicated by timestamp."""
        target = Path(path) if path is not None else self.cache_path(symbol, interval)
        target.parent.mkdir(parents=True, exist_ok=True)

        deduped = {c.timestamp: c for c in candles}
        ordered = [deduped[ts] for ts in sorted(deduped)]

        with open(target, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["timestamp", "open", "high", "low", "close", "volume"]
            )
            writer.writeheader()
            for c in ordered:
                writer.writerow(
                    {
                        "timestamp": c.timestamp,
                        "open": c.open,
                        "high": c.high,
                        "low": c.low,
                        "close": c.close,
                        "volume": c.volume,
                    }
                )
        return target

    def load_candles_csv(
        self,
        symbol: str,
        interval: str,
        path: str | Path | None = None,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> list[Candle]:
        """Load candles from CSV cache, returning `[]` if missing."""
        target = Path(path) if path is not None else self.cache_path(symbol, interval)
        if not target.exists():
            return []

        deduped: dict[int, Candle] = {}
        with open(target, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts = int(row["timestamp"])
                if start_ms is not None and ts < start_ms:
                    continue
                if end_ms is not None and ts > end_ms:
                    continue
                deduped[ts] = Candle(
                    timestamp=ts,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                )
        return [deduped[ts] for ts in sorted(deduped)]
