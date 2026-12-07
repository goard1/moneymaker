"""Human-readable and JSON report formatting for backtest results."""

from __future__ import annotations

from pathlib import Path

from src.models import BacktestResult


def format_backtest_report(result: BacktestResult) -> str:
    """Format a BacktestResult into a clean human-readable summary table."""
    layer_dist_str = (
        ", ".join(f"L{layer}:{count}" for layer, count in sorted(result.layer_distribution.items()))
        if result.layer_distribution
        else "None"
    )

    rows = [
        ("Initial Capital", f"${result.initial_capital:,.2f}"),
        ("Final Equity", f"${result.final_equity:,.2f}"),
        ("Total Return %", f"{result.total_return_pct:+.2f}%"),
        ("Max Drawdown %", f"{result.max_drawdown_pct:.2f}%"),
        ("Win Rate % (incl. unwinds)", f"{result.win_rate_pct:.2f}%"),
        ("Fill Model", result.fill_model),
        ("Entry Orders Placed/Expired", f"{result.entry_orders_placed}/{result.entry_orders_expired}"),
        ("Maker TP Touched, Not Filled", f"{result.tp_touch_no_fill}"),
        ("Total Trades", f"{result.total_trades}"),
        ("Closing Trades", f"{result.closing_trades}"),
        ("Max Layer Reached", f"{result.max_layer_reached}"),
        ("Partial Unwinds", f"{result.partial_unwind_count}"),
        ("Total Fees Paid", f"${result.total_fees_paid:,.4f}"),
        ("Total Funding Paid", f"${result.total_funding_paid:,.4f}"),
        ("Liquidations", f"{result.liquidations}"),
        ("Circuit Breakers", f"{result.circuit_breakers}"),
        ("Layer Distribution", layer_dist_str),
    ]
    if result.total_capital_injected > 0.0 or result.sweep_count > 0 or result.blowup_count > 0:
        rows.extend(
            [
                ("Profit Sweeps", f"{result.sweep_count}"),
                ("Vault Swept", f"${result.vault_swept_total:,.2f}"),
                ("Sub-Account Blowups", f"{result.blowup_count}"),
                ("Total Injected", f"${result.total_capital_injected:,.2f}"),
            ]
        )

    key_w = max(len(k) for k, _ in rows)
    val_w = max(len(v) for _, v in rows)
    width = key_w + val_w + 5
    border = "=" * width
    sep = "-" * width

    lines = [
        border,
        " BACKTEST PERFORMANCE SUMMARY ".center(width),
        border,
    ]
    for k, v in rows:
        lines.append(f" {k:<{key_w}} | {v:>{val_w}} ")
    lines.append(sep)
    return "\n".join(lines)


def save_backtest_report(result: BacktestResult, path: str | Path) -> tuple[Path, Path]:
    """Save BacktestResult as JSON and a paired human-readable text summary."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.suffix.lower() == ".json":
        json_path = target
        text_path = target.with_suffix(".txt")
    else:
        text_path = target
        json_path = target.with_suffix(".json")

    json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    text_path.write_text(format_backtest_report(result) + "\n", encoding="utf-8")
    return json_path, text_path
