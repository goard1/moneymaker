"""Daily runner for the carry + trend bot: backtest, paper trading and live rebalancing.

Examples::

    # research backtest of the bot itself on cached Binance daily data (CI cache) or Bybit
    python -m src.carry_trend.runner backtest --leverage 2

    # paper trading: one rebalance now, state kept in data/carry_trend_paper.json
    python -m src.carry_trend.runner paper --capital 10000
    python -m src.carry_trend.runner paper --loop          # every day at 00:05 UTC

    # live (dedicated Bybit sub-account in one-way mode). Prints orders without sending:
    python -m src.carry_trend.runner live --dry-run
    # sends orders on testnet; real money additionally needs --mainnet
    python -m src.carry_trend.runner live --mainnet

The live account must be a Unified Trading Account used ONLY by this bot: it
holds spot BTC (carry) and one-way linear perp positions, and it would fight the
martingale bot's hedge-mode positions if they shared an account.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from src.carry_trend.portfolio import Book, Order, apply_fill, apply_funding, plan_orders, simulate
from src.carry_trend.targets import CarryTrendParams

logger = logging.getLogger("carry_trend")
DAY_MS = 86_400_000
HISTORY_DAYS = 200  # >= min_history + lookback headroom


# ---------------------------------------------------------------------------
# Market data (public Bybit endpoints)
# ---------------------------------------------------------------------------
def fetch_daily_closes(symbols: list[str], days: int = HISTORY_DAYS, now_ms: int | None = None) -> pd.DataFrame:
    """Closed daily bars from Bybit (UTC days); the still-forming bar is dropped."""
    from src.data.bybit_fetcher import BybitDataFetcher

    now_ms = now_ms or int(time.time() * 1000)
    start = now_ms - (days + 2) * DAY_MS
    cols = {}
    with BybitDataFetcher(testnet=False) as f:
        for sym in symbols:
            candles = f.fetch_klines(sym, "1d", start, now_ms)
            candles = [c for c in candles if c.timestamp + DAY_MS <= now_ms]
            s = pd.Series({pd.Timestamp(c.timestamp, unit="ms"): c.close for c in candles}, dtype="float64")
            cols[sym] = s
    return pd.DataFrame(cols).sort_index()


def fetch_funding_events(symbols: list[str], start_ms: int, end_ms: int) -> list[tuple[int, str, float]]:
    from src.data.bybit_fetcher import BybitDataFetcher

    out: list[tuple[int, str, float]] = []
    if end_ms <= start_ms:
        return out
    with BybitDataFetcher(testnet=False) as f:
        for sym in symbols:
            for row in f.fetch_funding_history(sym, start_ms + 1, end_ms):
                out.append((int(row["timestamp_ms"]), sym, float(row["funding_rate"])))
    return sorted(out)


# ---------------------------------------------------------------------------
# Paper trading
# ---------------------------------------------------------------------------
def paper_step(state_path: Path, params: CarryTrendParams, capital: float, now_ms: int | None = None) -> dict[str, Any]:
    now_ms = now_ms or int(time.time() * 1000)
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    book = Book.from_dict(state["book"]) if "book" in state else Book(cash=capital)
    last_ms = int(state.get("last_run_ms", now_ms))

    close = fetch_daily_closes(params.universe, now_ms=now_ms)
    prices = {s: float(close[s].dropna().iloc[-1]) for s in close.columns if close[s].notna().any()}

    funding_flow = 0.0
    for _, sym, rate in fetch_funding_events(sorted(book.perp), last_ms, now_ms):
        funding_flow += apply_funding(book, {sym: rate}, prices)

    orders, tgt = plan_orders(close, book, params, prices)
    fees = sum(apply_fill(book, o, o.price, params) for o in orders)
    equity = book.equity(prices)
    entry = {
        "time": datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).isoformat(),
        "equity": equity, "fees": fees, "funding": funding_flow,
        "orders": [o.__dict__ for o in orders], "targets": tgt,
    }
    history = state.get("history", [])
    history.append(entry)
    state = {"book": book.to_dict(), "last_run_ms": now_ms, "start_capital": state.get("start_capital", capital),
             "params": params.model_dump(), "history": history[-400:]}
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
    return entry


# ---------------------------------------------------------------------------
# Live trading
# ---------------------------------------------------------------------------
def _step_round(qty: float, step: float) -> float:
    if step <= 0:
        return qty
    n = math.floor(abs(qty) / step + 1e-9)
    decimals = max(0, -int(math.floor(math.log10(step)))) if step < 1 else 0
    return math.copysign(round(n * step, decimals), qty)


class LiveAccount:
    """Thin wrapper over BybitLiveBroker's signed requests for spot + one-way linear trading."""

    def __init__(self, testnet: bool, base_url: str | None = None) -> None:
        from src.execution.bybit_broker import BybitLiveBroker
        from src.models import AppConfig

        key = os.getenv("BYBIT_API_KEY", "").strip()
        secret = os.getenv("BYBIT_API_SECRET", "").strip()
        if not key or not secret:
            raise SystemExit("BYBIT_API_KEY / BYBIT_API_SECRET are not set (.env)")
        self.broker = BybitLiveBroker(AppConfig(), key, secret, testnet=testnet, base_url=base_url)

    async def close(self) -> None:
        await self.broker.close()

    async def instruments(self, category: str, symbols: list[str]) -> dict[str, dict[str, float]]:
        out = {}
        for sym in symbols:
            p = await self.broker._request("GET", "/v5/market/instruments-info", params={"category": category, "symbol": sym})
            item = (p.get("result", {}).get("list") or [{}])[0]
            lot = item.get("lotSizeFilter", {})
            out[sym] = {
                "qty_step": float(lot.get("qtyStep") or lot.get("basePrecision") or 0),
                "min_qty": float(lot.get("minOrderQty") or 0),
                "min_notional": float(lot.get("minNotionalValue") or lot.get("minOrderAmt") or 0),
            }
        return out

    async def ensure_one_way(self) -> None:
        await self.broker._request("POST", "/v5/position/switch-mode",
                                   body={"category": "linear", "coin": "USDT", "mode": 0}, allow_idempotent=True)

    async def snapshot(self, carry_symbol: str) -> tuple[float, dict[str, float], dict[str, float]]:
        """(total_equity_usdt, perp_qty_by_symbol, spot_qty_by_symbol)."""
        bal = await self.broker._request("GET", "/v5/account/wallet-balance", params={"accountType": "UNIFIED"})
        acct = (bal.get("result", {}).get("list") or [{}])[0]
        equity = float(acct.get("totalEquity") or 0.0)
        coin = carry_symbol.replace("USDT", "")
        spot = {carry_symbol: 0.0}
        for c in acct.get("coin", []) or []:
            if c.get("coin") == coin:
                spot[carry_symbol] = float(c.get("walletBalance") or 0.0)
        pos = await self.broker._request("GET", "/v5/position/list", params={"category": "linear", "settleCoin": "USDT"})
        perp = {}
        for p in pos.get("result", {}).get("list") or []:
            size = float(p.get("size") or 0.0)
            if size:
                if int(p.get("positionIdx", 0)) != 0:
                    raise SystemExit("Account is in hedge mode with open positions; use a dedicated one-way sub-account.")
                perp[p["symbol"]] = size if p.get("side") == "Buy" else -size
        return equity, perp, spot

    async def market_order(self, order: Order, qty: float) -> dict[str, Any]:
        body: dict[str, Any] = {
            "category": "linear" if order.market == "perp" else "spot",
            "symbol": order.symbol,
            "side": "Buy" if qty > 0 else "Sell",
            "orderType": "Market",
            "qty": f"{abs(qty):.10f}".rstrip("0").rstrip("."),
            "orderLinkId": f"ct-{uuid.uuid4().hex[:24]}",
        }
        if order.market == "perp":
            body["positionIdx"] = 0
        else:
            body["marketUnit"] = "baseCoin"
        return await self.broker._request("POST", "/v5/order/create", body=body, retry_safe=True)


async def live_step(params: CarryTrendParams, testnet: bool, dry_run: bool, base_url: str | None,
                    max_order_frac: float = 1.5) -> dict[str, Any]:
    acct = LiveAccount(testnet=testnet, base_url=base_url)
    try:
        close = fetch_daily_closes(params.universe)
        prices = {s: float(close[s].dropna().iloc[-1]) for s in close.columns if close[s].notna().any()}
        equity, perp, spot = await acct.snapshot(params.carry_symbol)
        if equity <= 0:
            raise SystemExit("Account equity is zero")
        spot_val = sum(q * prices[s] for s, q in spot.items())
        book = Book(cash=equity - spot_val, perp=perp, spot=spot, perp_entry={s: prices[s] for s in perp})
        orders, tgt = plan_orders(close, book, params, prices)
        perp_specs = await acct.instruments("linear", sorted({o.symbol for o in orders if o.market == "perp"}))
        spot_specs = await acct.instruments("spot", sorted({o.symbol for o in orders if o.market == "spot"}))
        # reductions first (free margin / cash), then increases
        orders.sort(key=lambda o: 0 if (o.market == "perp" and abs(book.perp.get(o.symbol, 0) + o.qty) < abs(book.perp.get(o.symbol, 0)))
                    or (o.market == "spot" and o.qty < 0) else 1)
        sent = []
        if not dry_run:
            await acct.ensure_one_way()
        for o in orders:
            spec = (perp_specs if o.market == "perp" else spot_specs).get(o.symbol, {})
            qty = _step_round(o.qty, spec.get("qty_step", 0.0))
            if abs(qty) < spec.get("min_qty", 0.0) or abs(qty) * o.price < max(spec.get("min_notional", 0.0), params.min_order_usdt):
                logger.info("skip %s %s qty %.8f below exchange minimum", o.market, o.symbol, qty)
                continue
            if abs(qty) * o.price > max_order_frac * params.leverage * equity:
                raise SystemExit(f"Refusing oversized order {o.market} {o.symbol} {qty} (> {max_order_frac}x levered equity)")
            logger.info("%s %s %s qty=%s (~%.0f USDT)", "DRY" if dry_run else "SEND", o.market, o.symbol, qty, abs(qty) * o.price)
            if not dry_run:
                res = await acct.market_order(o, qty)
                sent.append({"order": o.__dict__, "qty": qty, "result": res.get("result")})
            else:
                sent.append({"order": o.__dict__, "qty": qty})
        return {"equity": equity, "targets": tgt, "orders": sent, "dry_run": dry_run, "testnet": testnet}
    finally:
        await acct.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _sleep_until_next_run(hour: int = 0, minute: int = 5) -> None:
    now = datetime.now(timezone.utc)
    nxt = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if nxt <= now:
        nxt += timedelta(days=1)
    logger.info("next run at %s UTC", nxt.isoformat())
    time.sleep((nxt - now).total_seconds())


def _params_from_args(args: argparse.Namespace) -> CarryTrendParams:
    p = CarryTrendParams()
    if args.leverage is not None:
        p.leverage = float(args.leverage)
    if args.lookback is not None:
        p.trend_lookback = int(args.lookback)
    return p


def _notify(text: str) -> None:
    try:
        from src.execution.telegram_notifier import TelegramNotifier

        n = TelegramNotifier()
        if n.enabled:
            asyncio.run(n.send(text))
    except Exception as exc:  # pragma: no cover
        logger.warning("telegram failed: %s", exc)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - CLI glue
    load_dotenv()
    ap = argparse.ArgumentParser(description="Carry + trend portfolio bot")
    ap.add_argument("mode", choices=["backtest", "paper", "live"])
    ap.add_argument("--leverage", type=float, default=None, help="default 3.0")
    ap.add_argument("--lookback", type=int, default=None, help="trend lookback days (validated: 20, 60)")
    ap.add_argument("--capital", type=float, default=10_000.0, help="paper starting capital")
    ap.add_argument("--state", default="data/carry_trend_paper.json")
    ap.add_argument("--loop", action="store_true", help="repeat daily at 00:05 UTC")
    ap.add_argument("--dry-run", action="store_true", help="live: print orders only")
    ap.add_argument("--mainnet", action="store_true", help="live: allow real-money Bybit mainnet")
    ap.add_argument("--cache-dir", default="data_cache/daily", help="backtest: Binance daily cache")
    ap.add_argument("--output", default=None, help="backtest: write JSON report here")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    params = _params_from_args(args)

    if args.mode == "backtest":
        from src.analysis.strategy_search import load_daily, metrics

        close, funding = load_daily(Path(args.cache_dir))
        split = pd.Timestamp("2024-12-01")
        eq = simulate(close[params.universe], funding[params.universe], params)["equity"]
        r = eq.pct_change().dropna()
        r = r[r.ne(0).cumsum() > 0]
        report = {"params": params.model_dump(), "all": metrics(r),
                  "discovery": metrics(r[r.index < split]), "holdout": metrics(r[r.index >= split])}
        text = json.dumps(report, indent=1, default=str)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(text, encoding="utf-8")
        print(text)
        return 0

    if args.mode == "live":
        from src.execution.runner import resolve_live_network

        base_url = os.getenv("BYBIT_BASE_URL", "").strip() or None
        testnet, err = resolve_live_network(args.mainnet, base_url, os.getenv("BYBIT_TESTNET", ""), True)
        if err:
            print(err)
            return 2

    while True:
        if args.mode == "paper":
            entry = paper_step(Path(args.state), params, args.capital)
            msg = f"[carry+trend paper] equity {entry['equity']:.2f} USDT, orders {len(entry['orders'])}, fees {entry['fees']:.2f}"
        else:
            entry = asyncio.run(live_step(params, testnet, args.dry_run, base_url))
            msg = f"[carry+trend live{' DRY' if args.dry_run else ''}{' testnet' if testnet else ''}] equity {entry['equity']:.2f} USDT, orders {len(entry['orders'])}"
        print(msg)
        _notify(msg)
        if not args.loop:
            return 0
        _sleep_until_next_run()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
