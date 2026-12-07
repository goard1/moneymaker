"""Shared position accounting for the backtest engine and the paper broker.

Before this module the backtest engine and the paper broker each carried their own
copy of the open/close/funding/liquidation/profit-sweep arithmetic, and the copies
had drifted apart (the paper broker never compounded the sweep wallet and filled
isolated liquidations at the liquidation price even when price gapped through it).
Both now call these functions, so a paper run and a backtest book the same trade
the same way. The live runner gets its fills from Bybit, so it only shares the
strategy/risk decisions and :mod:`src.core.fills`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.models import Candle, ExchangeConfig, PositionLeg, ProfitSweepConfig, Side, SymbolPositions


def reset_leg(leg: PositionLeg) -> None:
    leg.layers = 0
    leg.qty = 0.0
    leg.avg_price = 0.0
    leg.last_entry_price = 0.0
    leg.last_entry_qty = 0.0
    leg.first_entry_time_ms = None
    leg.accumulated_funding = 0.0
    leg.accumulated_fees = 0.0
    leg.trailing_active = False
    leg.trailing_extreme_price = None


def fee_rate(exchange: ExchangeConfig, is_maker: bool) -> float:
    return float(exchange.maker_fee_rate if is_maker else exchange.taker_fee_rate)


def apply_open(leg: PositionLeg, qty: float, price: float, fee: float, ts: int) -> bool:
    """Add one layer to ``leg``. Returns False (and changes nothing) for a non-positive qty."""
    prev_qty = leg.qty
    new_qty = prev_qty + qty
    if new_qty <= 0.0:
        return False
    leg.avg_price = (leg.avg_price * prev_qty + price * qty) / new_qty
    leg.qty = new_qty
    leg.layers += 1
    leg.last_entry_price = price
    leg.last_entry_qty = qty
    leg.accumulated_fees += fee
    if leg.first_entry_time_ms is None:
        leg.first_entry_time_ms = ts
    # A new layer moves avg_price, so any trailing-TP state is stale.
    leg.trailing_active = False
    leg.trailing_extreme_price = None
    return True


@dataclass(frozen=True)
class CloseFill:
    qty: float
    realized_pnl: float
    fee: float
    closed_funding: float
    layer_before: int


def apply_close(leg: PositionLeg, qty: float, price: float, rate: float) -> CloseFill | None:
    """Reduce ``leg`` by ``qty`` at ``price``; returns the booked fill or None if nothing closed."""
    if not leg.is_open or qty <= 0.0:
        return None
    actual_qty = min(qty, leg.qty)
    layer_before = leg.layers
    if leg.side == Side.LONG:
        realized = (price - leg.avg_price) * actual_qty
    else:
        realized = (leg.avg_price - price) * actual_qty
    fee = actual_qty * price * rate
    frac = actual_qty / leg.qty if leg.qty > 0.0 else 1.0
    closed_funding = leg.accumulated_funding * frac

    if actual_qty >= leg.qty - 1e-12:
        reset_leg(leg)
    else:
        leg.qty -= actual_qty
        leg.accumulated_funding *= max(0.0, 1.0 - frac)
        leg.accumulated_fees *= max(0.0, 1.0 - frac)
    return CloseFill(actual_qty, realized, fee, closed_funding, layer_before)


def apply_funding(leg: PositionLeg, mark_price: float, rate: float) -> float:
    """Settle one funding interval on ``leg``; returns the PnL (negative = paid)."""
    if not leg.is_open:
        return 0.0
    notional = leg.notional(mark_price)
    pnl = -notional * rate if leg.side == Side.LONG else notional * rate
    leg.accumulated_funding += pnl
    return pnl


def isolated_liquidation_price(leg: PositionLeg, leverage: float, mmr: float) -> float:
    lev = max(float(leverage), 1.0)
    if leg.side == Side.LONG:
        return leg.avg_price * (1.0 - 1.0 / lev) / max(1.0 - mmr, 1e-6)
    return leg.avg_price * (1.0 + 1.0 / lev) / (1.0 + mmr)


def isolated_liquidation_fill(
    leg: PositionLeg, candle: Candle, leverage: float, mmr: float
) -> tuple[float, float] | None:
    """(fill_price, liq_price) if ``candle`` liquidates ``leg``, else None.

    When the bar opens beyond the liquidation price the fill is the open (a gap),
    not the liquidation price.
    """
    if not leg.is_open or leg.avg_price <= 0.0:
        return None
    liq = isolated_liquidation_price(leg, leverage, mmr)
    if leg.side == Side.LONG:
        if candle.low > liq:
            return None
        px = min(candle.open, liq)
    else:
        if candle.high < liq:
            return None
        px = max(candle.open, liq)
    return max(px, 1e-6), liq


def worst_price(leg: PositionLeg, candle: Candle | None, fallback: float) -> float:
    """Adverse intrabar price for a leg (low for longs, high for shorts)."""
    if candle is None:
        return fallback
    return candle.low if leg.side == Side.LONG else candle.high


@dataclass
class SweepWallet:
    """Profit-sweep sub-account bookkeeping (sweep to vault, blow-up refill, compounding).

    ``cash`` stays with the caller; the methods take the current cash and return the
    new cash so the engine's local variables and the paper broker's attributes both fit.
    """

    enabled: bool
    base_wallet_unit: float
    wallet_unit: float
    reserve_base: float
    sweep_ratio: float
    current_sweep_target: float
    vault_swept_total: float = 0.0
    sweep_count: int = 0
    blowup_count: int = 0
    total_capital_injected: float = 0.0

    @classmethod
    def from_config(cls, ps: ProfitSweepConfig, initial_capital: float) -> "SweepWallet":
        enabled = bool(ps.enabled)
        if not enabled:
            cap = float(initial_capital)
            return cls(False, cap, cap, cap, 0.0, float("inf"))
        unit = float(ps.wallet_unit)
        ratio = float(ps.sweep_target) / max(unit, 1e-9)
        return cls(
            enabled=True,
            base_wallet_unit=unit,
            wallet_unit=unit,
            reserve_base=max(float(initial_capital), unit),
            sweep_ratio=ratio,
            current_sweep_target=float(ps.sweep_target),
            total_capital_injected=unit,
        )

    @property
    def starting_cash(self) -> float:
        return self.wallet_unit

    def account_equity(self, cash: float, unrealized: float) -> float:
        """Whole-bankroll equity: reserve + vault + sub-account - injected refills."""
        if not self.enabled:
            return cash + unrealized
        return self.reserve_base + self.vault_swept_total + cash + unrealized - self.total_capital_injected

    def net_profit(self, cash: float, unrealized: float) -> float:
        if not self.enabled:
            return cash + unrealized - self.reserve_base
        return self.vault_swept_total + cash + unrealized - self.total_capital_injected

    def _max_wallet(self, ps: ProfitSweepConfig) -> float:
        """Maximum compounded wallet size (``compound_max_mult <= 0`` means uncapped)."""
        if float(ps.compound_max_mult) <= 0.0:
            return float("inf")
        return self.base_wallet_unit * max(1.0, float(ps.compound_max_mult))

    def on_flat(self, cash: float, ps: ProfitSweepConfig) -> tuple[float, str | None]:
        """Call when every leg is flat. Returns (new_cash, "sweep" | "blowup" | None)."""
        if not self.enabled:
            return cash, None
        if cash >= self.current_sweep_target:
            self._sweep(cash, ps)
            self.sweep_count += 1
            return self.wallet_unit, "sweep"
        if cash <= self.wallet_unit * ps.blowup_floor_pct:
            self.blowup_count += 1
            if ps.auto_refill_on_blowup:
                if ps.compound_enabled and ps.compound_reset_on_blowup:
                    self._step_down(ps, cash=cash)
                self.total_capital_injected += max(0.0, self.wallet_unit - cash)
                return self.wallet_unit, "blowup"
            return cash, "blowup"
        return cash, None

    def on_liquidation(self, cash: float, ps: ProfitSweepConfig) -> float:
        """Account-wide liquidation: count a blow-up and refill the wallet if configured."""
        if not self.enabled:
            return cash
        self.blowup_count += 1
        if not ps.auto_refill_on_blowup:
            return cash
        cash = max(cash, 0.0)
        if ps.compound_enabled and ps.compound_reset_on_blowup:
            self._step_down(ps, cash=cash)
        self.total_capital_injected += max(0.0, self.wallet_unit - cash)
        return self.wallet_unit

    def _sweep(self, cash: float, ps: ProfitSweepConfig) -> None:
        profit = cash - self.wallet_unit
        if not ps.compound_enabled:
            self.vault_swept_total += profit
            return
        max_wallet = self._max_wallet(ps)
        if ps.compound_mode == "step_10pct":
            # Sweep everything, then resize the wallet to a % of the net bankroll,
            # funding the step-up from the vault so total equity is conserved.
            self.vault_swept_total += profit
            net_bankroll = max(
                self.base_wallet_unit,
                self.reserve_base
                + self.vault_swept_total
                - (self.total_capital_injected - self.base_wallet_unit),
            )
            target = min(
                max_wallet,
                max(self.base_wallet_unit, net_bankroll * max(0.01, float(ps.compound_wallet_pct))),
            )
            delta = target - self.wallet_unit
            if delta > 0.0 and self.vault_swept_total >= delta:
                self.vault_swept_total -= delta
                self.wallet_unit = target
        else:
            reinvest = profit * max(0.0, float(ps.compound_reinvest_pct))
            raw = self.wallet_unit + reinvest
            new_wallet = min(max_wallet, raw)
            reinvested = max(0.0, new_wallet - self.wallet_unit)
            self.vault_swept_total += max(0.0, profit - reinvested)
            self.wallet_unit = new_wallet
        self.current_sweep_target = self.wallet_unit * self.sweep_ratio

    def _step_down(self, ps: ProfitSweepConfig, cash: float = 0.0) -> None:
        max_wallet = self._max_wallet(ps)
        if ps.compound_mode == "step_10pct":
            net_bankroll = max(
                self.base_wallet_unit,
                self.account_equity(max(cash, 0.0), 0.0),
            )
            self.wallet_unit = min(
                max_wallet,
                max(
                    self.base_wallet_unit,
                    min(self.wallet_unit, net_bankroll * max(0.01, float(ps.compound_wallet_pct))),
                ),
            )
        elif ps.compound_mode == "ratchet_10pct":
            # After a blowup, resize next bullet to 10% (compound_wallet_pct) of the
            # remaining total equity (vault + residual cash), with base_wallet_unit floor.
            remaining_equity = max(0.0, self.account_equity(max(cash, 0.0), 0.0))
            target = remaining_equity * max(0.01, float(ps.compound_wallet_pct))
            self.wallet_unit = min(max_wallet, max(self.base_wallet_unit, target))
        else:
            self.wallet_unit = self.base_wallet_unit
        self.current_sweep_target = self.wallet_unit * self.sweep_ratio

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["current_sweep_target"] == float("inf"):
            d["current_sweep_target"] = None
        return d

    def restore(self, raw: dict[str, Any]) -> None:
        for key in (
            "wallet_unit",
            "vault_swept_total",
            "total_capital_injected",
        ):
            if key in raw and raw[key] is not None:
                setattr(self, key, float(raw[key]))
        for key in ("sweep_count", "blowup_count"):
            if key in raw and raw[key] is not None:
                setattr(self, key, int(raw[key]))
        if raw.get("current_sweep_target") is not None:
            self.current_sweep_target = float(raw["current_sweep_target"])
        elif self.enabled:
            self.current_sweep_target = self.wallet_unit * self.sweep_ratio


def position_state_summary(
    positions: SymbolPositions, price: float, equity: float, leverage: float
) -> dict[str, Any]:
    """Position block of the AI MarketContext (same keys in backtest, paper and live)."""
    px = price
    eq = max(equity, 1e-9)
    long_notional = positions.long_leg.notional(px) if px > 0 else 0.0
    short_notional = positions.short_leg.notional(px) if px > 0 else 0.0
    sym_margin = (long_notional + short_notional) / max(leverage, 1)

    def _u_pct(leg: PositionLeg) -> float:
        if not leg.is_open or leg.avg_price <= 0.0 or px <= 0.0:
            return 0.0
        return round((leg.unrealized_pnl(px) / (leg.avg_price * leg.qty)) * 100.0, 4)

    hedge_ratio = 0.0
    if max(long_notional, short_notional) > 0.0:
        hedge_ratio = round(min(long_notional, short_notional) / max(long_notional, short_notional), 4)

    return {
        "long_layers": positions.long_leg.layers,
        "long_qty": positions.long_leg.qty,
        "long_avg_price": positions.long_leg.avg_price,
        "long_unrealized_pnl_pct": _u_pct(positions.long_leg),
        "short_layers": positions.short_leg.layers,
        "short_qty": positions.short_leg.qty,
        "short_avg_price": positions.short_leg.avg_price,
        "short_unrealized_pnl_pct": _u_pct(positions.short_leg),
        "hedge_ratio": hedge_ratio,
        "account_margin_usage_pct": round((sym_margin / eq) * 100.0, 4),
    }
