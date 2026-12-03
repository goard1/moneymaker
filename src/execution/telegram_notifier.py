"""Lightweight Telegram Bot API notifier for live trading alerts."""

from __future__ import annotations

import logging
import os

import httpx

from src.models import OrderAction, TradeRecord

logger = logging.getLogger(__name__)


class TelegramNotifier:
    """Async Telegram notifier that safely no-ops when credentials are absent."""

    def __init__(
        self,
        bot_token: str | None = None,
        chat_id: str | None = None,
    ) -> None:
        self.bot_token = (
            bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
        ).strip()
        self.chat_id = (
            chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")
        ).strip()

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    async def send(self, text: str) -> bool:
        """Send a plain-text/Markdown alert to Telegram. Never raises."""
        if not self.enabled:
            return False
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "disable_web_page_preview": True,
        }
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(url, json=payload)
                if resp.status_code >= 400:
                    logger.warning(
                        "Telegram API error %s: %s", resp.status_code, resp.text[:200]
                    )
                    return False
            return True
        except Exception as exc:
            logger.warning("Failed to send Telegram alert: %s", exc)
            return False

    async def notify_start(
        self,
        symbols: list[str],
        testnet: bool,
        equity: float,
    ) -> bool:
        mode = "TESTNET/DEMO" if testnet else "MAINNET (REAL)"
        msg = (
            f"🚀 [Moneymaker] 봇 시작 ({mode})\n"
            f"• 종목: {', '.join(symbols)}\n"
            f"• 현재 자산: ${equity:,.2f}"
        )
        return await self.send(msg)

    async def notify_trade(
        self,
        trade: TradeRecord,
        equity: float,
        sweep_target: float | None = None,
    ) -> bool:
        if trade.action == OrderAction.CLOSE_TP:
            msg = (
                f"✅ [익절 청산] {trade.symbol} {trade.side.value} L{trade.layer}\n"
                f"• 가격: ${trade.price:,.4f} | 수량: {trade.qty}\n"
                f"• 추정 순손익: ${trade.realized_pnl:+,.2f} (수수료 ${trade.fee:,.2f})\n"
                f"• 현재 자산: ${equity:,.2f}"
            )
            if sweep_target is not None and sweep_target > 0 and equity >= sweep_target:
                msg += f"\n💰 [Profit Sweep 목표 도달] 자산(${equity:,.2f}) >= 목표(${sweep_target:,.2f}) — 금고 이체 확인!"
            return await self.send(msg)

        if trade.action == OrderAction.OPEN_LAYER and trade.layer >= 4:
            msg = (
                f"⚠️ [고레이어 물타기 L{trade.layer}] {trade.symbol} {trade.side.value}\n"
                f"• 가격: ${trade.price:,.4f} | 수량: {trade.qty}\n"
                f"• 사유: {trade.reason}\n"
                f"• 현재 자산: ${equity:,.2f}"
            )
            return await self.send(msg)

        if trade.action in (OrderAction.CIRCUIT_BREAKER, OrderAction.TIME_EXIT):
            msg = (
                f"🛑 [{trade.action.value}] {trade.symbol} {trade.side.value} L{trade.layer}\n"
                f"• 가격: ${trade.price:,.4f} | 손익: ${trade.realized_pnl:+,.2f}\n"
                f"• 사유: {trade.reason}"
            )
            return await self.send(msg)

        if trade.action == OrderAction.OPEN_LAYER and trade.layer == 1:
            msg = (
                f"📌 [신규 L1 진입] {trade.symbol} {trade.side.value}\n"
                f"• 가격: ${trade.price:,.4f} | 수량: {trade.qty}"
            )
            return await self.send(msg)

        return False
