"""End-to-end tests of one iteration of ``run_live_command`` with a fake Bybit.

The real-money loop used to have almost no test coverage. These tests drive the
whole poll cycle against in-memory fakes of the broker, the public data fetcher
and the news fetcher, and assert on the orders the loop tries to place.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

import src.execution.runner as runner
from src.data.synthetic import generate_synthetic_1m_candles, resample_candles
from src.models import Candle, utc_now_ms

TF_MIN = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240}


class FakeFetcher:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        now = utc_now_ms()
        start = ((now - 40 * 86_400_000) // 86_400_000) * 86_400_000
        n = (now - start) // 60_000
        self.by_symbol: dict[str, dict[str, list[Candle]]] = {}
        for i, (sym, px) in enumerate((("BTCUSDT", 60_000.0), ("ETHUSDT", 3_000.0), ("SOLUSDT", 150.0))):
            c1 = generate_synthetic_1m_candles(
                num_candles=int(n), start_ms=start, start_price=px, regime="range", seed=7 + i
            )
            self.by_symbol[sym] = {tf: resample_candles(c1, m) for tf, m in TF_MIN.items() if m > 1}

    def fetch_klines(self, sym: str, interval: str, start_ms: int, end_ms: int, **_: Any) -> list[Candle]:
        bars = self.by_symbol.get(sym, {}).get(interval, [])
        return [c for c in bars if start_ms <= c.timestamp <= end_ms]

    def fetch_funding_history(self, sym: str, start_ms: int, end_ms: int, **_: Any) -> list[dict]:
        return [{"symbol": sym, "timestamp_ms": end_ms - 1, "funding_rate": 0.0001}]

    def close(self) -> None:
        pass


class FakeNews:
    def fetch_headlines(self, *args: Any, **kwargs: Any) -> list[str]:
        return []

    def close(self) -> None:
        pass


class FakeBroker:
    instances: list["FakeBroker"] = []
    positions: list[dict] = []
    closed_pnl: list[dict] = []
    equity: float = 10_000.0

    def __init__(self, *args: Any, base_url: str | None = None, **kwargs: Any) -> None:
        self.base_url = base_url or "https://api-demo.bybit.com"
        self.orders: list[tuple[Any, dict]] = []
        self.cancels: list[dict] = []
        FakeBroker.instances.append(self)

    async def __aenter__(self) -> "FakeBroker":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    async def set_hedge_mode(self, **_: Any) -> dict:
        return {}

    async def set_leverage(self, *_: Any, **__: Any) -> dict:
        return {}

    async def get_wallet_balance(self, **_: Any) -> dict:
        eq = str(FakeBroker.equity)
        return {"list": [{"totalEquity": eq, "totalAvailableBalance": eq}]}

    async def get_positions(self, **_: Any) -> list[dict]:
        return list(FakeBroker.positions)

    async def get_open_orders(self, **_: Any) -> list[dict]:
        return []

    async def get_closed_pnl(self, **_: Any) -> list[dict]:
        return list(FakeBroker.closed_pnl)

    async def place_order(self, intent: Any, **kwargs: Any) -> dict:
        self.orders.append((intent, kwargs))
        return {"retCode": 0}

    async def cancel_order(self, symbol: str, **kwargs: Any) -> dict:
        self.cancels.append({"symbol": symbol, **kwargs})
        return {"retCode": 0}


@pytest.fixture()
def live_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    FakeBroker.instances = []
    FakeBroker.positions = []
    FakeBroker.closed_pnl = []
    FakeBroker.equity = 10_000.0
    monkeypatch.setattr(runner, "BybitLiveBroker", FakeBroker)
    monkeypatch.setattr(runner, "BybitDataFetcher", FakeFetcher)
    monkeypatch.setattr(runner, "NewsFetcher", FakeNews)
    monkeypatch.setenv("BYBIT_API_KEY", "k")
    monkeypatch.setenv("BYBIT_API_SECRET", "s")
    monkeypatch.setenv("BYBIT_BASE_URL", "https://api-demo.bybit.com")
    monkeypatch.setenv("BYBIT_TESTNET", "true")
    monkeypatch.setenv("MONEYMAKER_AI_MODE", "local")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _args(state: Path, **over: Any) -> argparse.Namespace:
    base = dict(
        config=str(Path(__file__).resolve().parent.parent / "config" / "settings_5m_active.yaml"),
        state=str(state),
        confirm_live=True,
        mainnet=False,
        duration=0.0,
    )
    base.update(over)
    return argparse.Namespace(**base)


def _short_l4_position(sym: str = "BTCUSDT", qty: float = 1.2) -> dict:
    return {
        "symbol": sym,
        "size": str(qty),
        "positionIdx": 2,
        "avgPrice": "55000",
        "markPrice": "60000",
        "side": "Sell",
        "curRealisedPnl": "0",
    }


def _orders() -> list[Any]:
    return [o for b in FakeBroker.instances for o, _ in b.orders]


def test_live_loop_runs_one_cycle_and_saves_state(live_env: Path) -> None:
    state = live_env / "live_state.json"
    rc = asyncio.run(runner.run_live_command(_args(state)))
    assert rc == 0
    saved = json.loads(state.read_text())
    assert saved["mode"] == "live_demo"
    assert "risk_state" in saved and saved["risk_state"]["peak_equity"] > 0


def test_mainnet_without_flag_refused_before_any_connection(live_env: Path, monkeypatch) -> None:
    monkeypatch.delenv("BYBIT_BASE_URL")
    monkeypatch.setenv("BYBIT_TESTNET", "false")
    rc = asyncio.run(runner.run_live_command(_args(live_env / "s.json")))
    assert rc == 2
    assert FakeBroker.instances == []


def test_historical_closed_pnl_never_triggers_partial_unwind(live_env: Path) -> None:
    FakeBroker.positions = [_short_l4_position()]
    old_ts = utc_now_ms() - 3 * 86_400_000
    FakeBroker.closed_pnl = [
        {
            "orderId": "old-1",
            "symbol": "BTCUSDT",
            "side": "Sell",
            "closedSize": "0.5",
            "avgExitPrice": "61000",
            "avgEntryPrice": "59000",
            "closedPnl": "1000",
            "updatedTime": str(old_ts),
        }
    ]
    state = live_env / "live_state.json"
    # Short leg is L4 (unwind-eligible) per saved state
    state.write_text(
        json.dumps(
            {
                "positions": {
                    "BTCUSDT": {
                        "short_leg": {"qty": 1.2, "layers": 4, "avg_price": 55000.0, "last_entry_price": 58000.0}
                    }
                }
            }
        )
    )
    rc = asyncio.run(runner.run_live_command(_args(state)))
    assert rc == 0
    assert not any(o.action == runner.OrderAction.PARTIAL_UNWIND for o in _orders())


def test_profit_realized_this_session_does_trigger_partial_unwind(live_env: Path) -> None:
    FakeBroker.positions = [_short_l4_position()]
    state = live_env / "live_state.json"
    state.write_text(
        json.dumps(
            {
                "positions": {
                    "BTCUSDT": {
                        "short_leg": {"qty": 1.2, "layers": 4, "avg_price": 55000.0, "last_entry_price": 58000.0}
                    }
                }
            }
        )
    )
    FakeBroker.closed_pnl = [
        {
            "orderId": "new-1",
            "symbol": "BTCUSDT",
            "side": "Sell",
            "closedSize": "0.5",
            "avgExitPrice": "61000",
            "avgEntryPrice": "59000",
            "closedPnl": "1000",
            "updatedTime": str(utc_now_ms() + 60_000),
        }
    ]
    rc = asyncio.run(runner.run_live_command(_args(state)))
    assert rc == 0
    assert any(o.action == runner.OrderAction.PARTIAL_UNWIND for o in _orders())


def test_restored_cooldown_blocks_new_entries(live_env: Path) -> None:
    state = live_env / "live_state.json"
    state.write_text(
        json.dumps({"risk_state": {"peak_equity": 10_000.0, "cooldown_until_ms": utc_now_ms() + 3_600_000}})
    )
    rc = asyncio.run(runner.run_live_command(_args(state)))
    assert rc == 0
    assert not any(o.action == runner.OrderAction.OPEN_LAYER for o in _orders())
    saved = json.loads(state.read_text())
    assert saved["risk_state"]["cooldown_until_ms"] is not None


def test_position_without_saved_state_gets_estimated_layer(live_env: Path) -> None:
    FakeBroker.positions = [_short_l4_position(qty=1.2)]
    state = live_env / "live_state.json"
    rc = asyncio.run(runner.run_live_command(_args(state)))
    assert rc == 0
    saved = json.loads(state.read_text())
    assert saved["positions"]["BTCUSDT"]["short_leg"]["layers"] >= 4
