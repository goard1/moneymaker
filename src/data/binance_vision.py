"""Download Binance USDT-M futures 1m klines + funding from data.binance.vision.

Fallback data source for research when the Bybit API is unreachable (for
example from CI runners in regions Bybit blocks). Prices of the same perpetual
on Binance and Bybit differ by a few basis points, which does not matter for
statistics such as variance ratios or the L1 signal study, but absolute
backtest P&L should still be confirmed on Bybit data before live decisions.

Writes the same formats the rest of the code reads::

    data_cache/<SYMBOL>_1m.csv          timestamp,open,high,low,close,volume
    data_cache/<SYMBOL>_funding.json    [{"symbol", "timestamp_ms", "funding_rate"}]

Usage::

    python -m src.data.binance_vision --symbol BTCUSDT --symbol XRPUSDT --start 2025-12 --end 2026-11
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BASE = "https://data.binance.vision/data/futures/um/monthly"


def months(start: str, end: str) -> list[str]:
    """Inclusive list of YYYY-MM strings."""
    y, m = (int(x) for x in start.split("-"))
    ey, em = (int(x) for x in end.split("-"))
    out = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def _download_zip_csv(url: str, retries: int = 4) -> list[list[str]]:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                data = resp.read()
            break
        except Exception as exc:  # pragma: no cover - network
            if attempt == retries - 1:
                raise
            logger.warning("retry %s after %s", url, exc)
            time.sleep(2**attempt)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        name = zf.namelist()[0]
        text = zf.read(name).decode("utf-8")
    return [row for row in csv.reader(io.StringIO(text)) if row]


def parse_klines(rows: list[list[str]]) -> list[dict[str, Any]]:
    """Binance kline rows (with or without header) -> candle dicts."""
    out = []
    for row in rows:
        if not row[0].strip().isdigit():
            continue  # header
        ts = int(row[0])
        if ts > 10**14:  # microseconds (newer files)
            ts //= 1000
        out.append(
            {
                "timestamp": ts,
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5]),
            }
        )
    return out


def parse_funding(rows: list[list[str]], symbol: str) -> list[dict[str, Any]]:
    """Binance fundingRate rows (calc_time, funding_interval_hours, last_funding_rate)."""
    out = []
    for row in rows:
        if not row[0].strip().isdigit():
            continue
        ts = int(row[0])
        if ts > 10**14:
            ts //= 1000
        # Binance stamps funding a few ms after the hour; snap to the minute
        ts = ts // 60_000 * 60_000
        out.append({"symbol": symbol, "timestamp_ms": ts, "funding_rate": float(row[-1])})
    return out


def download(symbol: str, start: str, end: str, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    candles: dict[int, dict[str, Any]] = {}
    funding: dict[int, dict[str, Any]] = {}
    for ym in months(start, end):
        k_url = f"{BASE}/klines/{symbol}/1m/{symbol}-1m-{ym}.zip"
        logger.info("GET %s", k_url)
        for c in parse_klines(_download_zip_csv(k_url)):
            candles[c["timestamp"]] = c
        f_url = f"{BASE}/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
        try:
            for f in parse_funding(_download_zip_csv(f_url), symbol):
                funding[f["timestamp_ms"]] = f
        except Exception as exc:  # pragma: no cover - network
            logger.warning("no funding for %s %s: %s", symbol, ym, exc)

    csv_path = out_dir / f"{symbol}_1m.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["timestamp", "open", "high", "low", "close", "volume"])
        w.writeheader()
        for ts in sorted(candles):
            w.writerow(candles[ts])
    f_path = out_dir / f"{symbol}_funding.json"
    f_path.write_text(json.dumps([funding[t] for t in sorted(funding)]), encoding="utf-8")
    logger.info("%s: %d candles, %d funding rows", symbol, len(candles), len(funding))
    return csv_path, f_path


def main() -> None:  # pragma: no cover - CLI glue
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--symbol", action="append", required=True)
    ap.add_argument("--start", required=True, help="YYYY-MM (inclusive)")
    ap.add_argument("--end", required=True, help="YYYY-MM (inclusive)")
    ap.add_argument("--out-dir", default="data_cache")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for sym in args.symbol:
        download(sym, args.start, args.end, Path(args.out_dir))


if __name__ == "__main__":  # pragma: no cover
    main()
