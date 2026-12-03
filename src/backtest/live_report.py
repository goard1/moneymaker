"""Persistent live trade history and daily/weekly PnL report CLI."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.models import OrderAction, TradeRecord, utc_now_ms

CLOSING_ACTIONS = {
    OrderAction.CLOSE_TP,
    OrderAction.TIME_EXIT,
    OrderAction.CIRCUIT_BREAKER,
}


def append_live_trade(
    trade: TradeRecord,
    path: str | Path = "live_trades_history.jsonl",
) -> None:
    """Append a single TradeRecord as one JSON line."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(trade.model_dump_json() + "\n")


def load_live_trades(
    path: str | Path = "live_trades_history.jsonl",
) -> list[TradeRecord]:
    """Load persisted TradeRecord lines from JSONL, ignoring malformed lines."""
    target = Path(path)
    if not target.exists():
        return []
    records: list[TradeRecord] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(TradeRecord.model_validate_json(line))
            except Exception:
                continue
    return records


def _window_stats(trades: list[TradeRecord]) -> dict[str, Any]:
    closes = [t for t in trades if t.action in CLOSING_ACTIONS]
    wins = sum(1 for t in closes if t.realized_pnl > 0.0)
    realized = sum(t.realized_pnl for t in closes)
    fees = sum(t.fee for t in trades)
    max_layer = max((t.layer for t in trades), default=0)
    win_rate = (wins / len(closes) * 100.0) if closes else 0.0
    return {
        "total_orders": len(trades),
        "closing_trades": len(closes),
        "wins": wins,
        "win_rate_pct": win_rate,
        "realized_pnl": realized,
        "total_fees": fees,
        "max_layer": max_layer,
    }


def summarize_live_trades(
    trades: list[TradeRecord],
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Summarize daily (24h/UTC day), weekly (7d), and all-time live performance."""
    ref_ms = now_ms if now_ms is not None else utc_now_ms()
    day_start_dt = datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    day_start_ms = int(day_start_dt.timestamp() * 1000)
    week_start_ms = ref_ms - 7 * 86_400_000

    today_trades = [t for t in trades if t.timestamp_ms >= day_start_ms]
    week_trades = [t for t in trades if t.timestamp_ms >= week_start_ms]

    by_symbol: dict[str, list[TradeRecord]] = defaultdict(list)
    for t in trades:
        by_symbol[t.symbol].append(t)

    return {
        "today": _window_stats(today_trades),
        "weekly_7d": _window_stats(week_trades),
        "all_time": _window_stats(trades),
        "by_symbol": {sym: _window_stats(sym_trades) for sym, sym_trades in sorted(by_symbol.items())},
    }


def format_live_pnl_report(
    trades: list[TradeRecord],
    now_ms: int | None = None,
) -> str:
    """Format a human-readable Korean/English live PnL summary report."""
    summary = summarize_live_trades(trades, now_ms=now_ms)
    if not trades:
        return (
            "============================================================\n"
            "  Moneymaker 실전/가상 매매 일일·주간 손익 리포트\n"
            "============================================================\n"
            "  아직 기록된 실전 체결 내역이 없습니다.\n"
            "  (3_run_bybit_virtual.bat 실행 후 체결이 발생하면 자동 누적됩니다.)\n"
            "============================================================"
        )

    lines = [
        "============================================================",
        "  Moneymaker 실전/가상 매매 일일·주간 손익 리포트",
        "============================================================",
    ]
    for label, key in [
        ("오늘 (UTC 기준)", "today"),
        ("최근 7일 (주간)", "weekly_7d"),
        ("전체 누적", "all_time"),
    ]:
        s = summary[key]
        lines.append(
            f"  [{label}] 청산 {s['closing_trades']}건 (승률 {s['win_rate_pct']:.1f}%) | "
            f"순손익 ${s['realized_pnl']:+,.2f} | 수수료 ${s['total_fees']:,.2f} | "
            f"최대레이어 L{s['max_layer']}"
        )

    if summary["by_symbol"]:
        lines.append("------------------------------------------------------------")
        lines.append("  [종목별 누적]")
        for sym, s in summary["by_symbol"].items():
            lines.append(
                f"  • {sym:<10} 청산 {s['closing_trades']:>4}건 ({s['win_rate_pct']:>5.1f}%) | "
                f"순손익 ${s['realized_pnl']:+,.2f} | 수수료 ${s['total_fees']:,.2f}"
            )
    lines.append("============================================================")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live trading daily/weekly PnL report")
    parser.add_argument(
        "--history",
        default="live_trades_history.jsonl",
        help="Path to live trades JSONL file",
    )
    args = parser.parse_args(argv)
    trades = load_live_trades(args.history)
    print(format_live_pnl_report(trades))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
