"""Order planning and a daily simulator for the carry + trend book.

``plan_orders`` is used by the backtest, the paper runner and the live runner,
so all three trade the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.carry_trend.targets import CarryTrendParams, target_book


@dataclass
class Book:
    """Holdings in units of coin. ``cash`` is USDT (spot purchases are paid from it)."""

    cash: float
    perp: dict[str, float] = field(default_factory=dict)
    spot: dict[str, float] = field(default_factory=dict)
    perp_entry: dict[str, float] = field(default_factory=dict)  # last mark used for P&L

    def equity(self, prices: dict[str, float]) -> float:
        perp_upnl = sum(q * (prices[s] - self.perp_entry.get(s, prices[s])) for s, q in self.perp.items())
        spot_val = sum(q * prices[s] for s, q in self.spot.items())
        return self.cash + perp_upnl + spot_val

    def to_dict(self) -> dict:
        return {"cash": self.cash, "perp": self.perp, "spot": self.spot, "perp_entry": self.perp_entry}

    @classmethod
    def from_dict(cls, d: dict) -> "Book":
        return cls(cash=float(d["cash"]), perp=dict(d.get("perp", {})), spot=dict(d.get("spot", {})),
                   perp_entry=dict(d.get("perp_entry", {})))


@dataclass
class Order:
    market: str      # "perp" | "spot"
    symbol: str
    qty: float       # signed, coin units (+ buy, - sell)
    price: float     # reference price used for planning

    @property
    def notional(self) -> float:
        return abs(self.qty) * self.price


def plan_orders(
    close: pd.DataFrame,
    book: Book,
    params: CarryTrendParams,
    prices: dict[str, float] | None = None,
) -> tuple[list[Order], dict[str, dict[str, float]]]:
    """Orders that move ``book`` to the target of the last close row (with a no-trade band)."""
    last = close.iloc[-1]
    px = prices or {s: float(last[s]) for s in close.columns if pd.notna(last[s])}
    equity = book.equity(px)
    tgt = target_book(close, params)
    band = max(params.rebalance_band * equity, params.min_order_usdt)
    orders: list[Order] = []
    for market, targets, held in (("perp", tgt["perp"], book.perp), ("spot", tgt["spot"], book.spot)):
        for sym in sorted(set(targets) | set(held)):
            if sym not in px or px[sym] <= 0:
                continue
            want = targets.get(sym, 0.0) * equity / px[sym]
            delta = want - held.get(sym, 0.0)
            # always allow a full close; otherwise skip changes inside the band
            closing = abs(want) < 1e-12 and abs(held.get(sym, 0.0)) > 0
            if abs(delta) * px[sym] >= band or (closing and abs(delta) * px[sym] >= params.min_order_usdt):
                orders.append(Order(market, sym, delta, px[sym]))
    return orders, tgt


def apply_fill(book: Book, order: Order, fill_price: float, params: CarryTrendParams) -> float:
    """Apply a filled order to ``book``; returns the fee paid."""
    fee_rate = params.perp_fee if order.market == "perp" else params.spot_fee
    fee = abs(order.qty) * fill_price * fee_rate
    book.cash -= fee
    if order.market == "perp":
        old = book.perp.get(order.symbol, 0.0)
        # realise P&L of the existing position at the fill price, then re-mark
        mark = book.perp_entry.get(order.symbol, fill_price)
        book.cash += old * (fill_price - mark)
        book.perp[order.symbol] = old + order.qty
        book.perp_entry[order.symbol] = fill_price
        if abs(book.perp[order.symbol]) < 1e-12:
            book.perp.pop(order.symbol)
            book.perp_entry.pop(order.symbol, None)
    else:
        book.cash -= order.qty * fill_price
        book.spot[order.symbol] = book.spot.get(order.symbol, 0.0) + order.qty
        if abs(book.spot[order.symbol]) < 1e-12:
            book.spot.pop(order.symbol)
    return fee


def apply_funding(book: Book, rates: dict[str, float], prices: dict[str, float]) -> float:
    """Funding cash flow for one or more settlements: longs pay ``rate``, shorts receive it."""
    flow = 0.0
    for sym, q in book.perp.items():
        r = rates.get(sym, 0.0)
        if r:
            flow -= q * prices[sym] * r
    book.cash += flow
    return flow


def simulate(
    close: pd.DataFrame,
    funding: pd.DataFrame,
    params: CarryTrendParams,
    initial: float = 10_000.0,
) -> pd.DataFrame:
    """Daily simulation of the bot: funding, mark-to-market, then rebalance at each close."""
    book = Book(cash=initial)
    rows = []
    for i, day in enumerate(close.index):
        row = close.iloc[i]
        prices = {s: float(row[s]) for s in close.columns if pd.notna(row[s])}
        held = set(book.perp) | set(book.spot)
        if any(s not in prices for s in held):
            rows.append({"date": day, "equity": rows[-1]["equity"] if rows else initial, "fees": 0.0})
            continue
        fund = apply_funding(book, {s: float(funding.at[day, s]) for s in book.perp if s in funding.columns}, prices)
        fees = 0.0
        if i >= 1:
            orders, _ = plan_orders(close.iloc[: i + 1], book, params, prices)
            for o in orders:
                fees += apply_fill(book, o, o.price, params)
        eq = book.equity(prices)
        rows.append({"date": day, "equity": eq, "fees": fees, "funding": fund})
        if eq <= 0:
            break
    return pd.DataFrame(rows).set_index("date")
