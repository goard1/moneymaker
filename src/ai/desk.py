"""GrokDesk + Catminal inspired Multi-Seat Trading Desk & API Cost Guard.

Combines:
1. Catminal (rgkdegen/catminal) pipeline: SCAN -> ASK -> RISK_VETO -> GATE -> ACT
   with strict spend caps, per-symbol cooldowns, and deduplication caching to
   prevent runaway LLM API bills.
2. GrokDesk (GrokDesk/grokdesk) multi-seat architecture:
   - SIGNAL seat: technical / diagonal-structure / regime scoring (0 LLM calls)
   - WHALE seat: derivatives (funding/OI) & news sentiment scoring (0 LLM calls)
   - RISK seat: hard veto before any LLM call is made
   - JOURNAL seat: append-only JSONL ticket ledger + JSON cost report
"""

from __future__ import annotations

import argparse
import json
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.models import (
    AIGateConfig,
    MarketContext,
    MarketRegime,
    OrderIntent,
    Side,
    utc_now_ms,
)

# Estimated USD per 1M tokens (input / output)
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "claude-3-5-haiku-latest": {"input": 0.80, "output": 4.00},
    "claude-3-5-sonnet-latest": {"input": 3.00, "output": 15.00},
    "grok-2-latest": {"input": 2.00, "output": 10.00},
    "mock": {"input": 0.0, "output": 0.0},
}
_DEFAULT_PRICING = {"input": 0.50, "output": 2.00}

# Average prompt + response footprint used to estimate saved cost on skipped calls
_AVG_CALL_INPUT_TOKENS = 420
_AVG_CALL_OUTPUT_TOKENS = 110


def estimate_call_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    pricing = MODEL_PRICING_PER_1M.get(model, _DEFAULT_PRICING)
    return (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000.0


class DeskTicket(BaseModel):
    """Single trade-review ticket evaluated by the multi-seat desk."""

    ticket_id: str
    timestamp_ms: int
    symbol: str
    side: Side
    layer: int
    signal_score: float
    whale_score: float
    desk_score: float
    risk_veto: bool = False
    outcome: str  # APPROVED | REDUCED | REJECTED_LOCAL | REJECTED_LLM | CACHED | BUDGET_GUARD
    llm_called: bool = False
    est_cost_usd: float = 0.0
    reason: str = ""


class APICostTracker:
    """Tracks real-time LLM API usage, enforces rate/budget caps, and projects monthly cost."""

    def __init__(
        self,
        config: AIGateConfig,
        report_path: str | Path = "logs/ai_cost_report.json",
    ) -> None:
        self.config = config
        self.report_path = Path(report_path)
        self.started_at_ms: int = utc_now_ms()
        self._call_timestamps_ms: deque[int] = deque()
        self._last_symbol_call_ms: dict[str, int] = {}
        # Separate quota pools: "entry" (L3+/countertrend reviews, top priority) and
        # "background" (periodic regime checks). Background calls are counted and
        # capped on their own, so they can never use up the entry-review quota.
        self._pool_hour: dict[str, deque[int]] = {"entry": deque(), "background": deque()}
        self._pool_day_calls: dict[str, int] = {"entry": 0, "background": 0}
        self._pool_day_cost: dict[str, float] = {"entry": 0.0, "background": 0.0}
        self._day_key: str = self._utc_day(self.started_at_ms)

        self.calls_total: int = 0
        self.calls_today: int = 0
        self.cache_hits: int = 0
        self.local_veto_skips: int = 0
        self.budget_skips: int = 0

        self.est_input_tokens: int = 0
        self.est_output_tokens: int = 0
        self.est_cost_usd_today: float = 0.0
        self.est_cost_usd_total: float = 0.0
        self.est_saved_usd: float = 0.0

    @staticmethod
    def _utc_day(ts_ms: int) -> str:
        return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")

    def _roll_day_if_needed(self, now_ms: int) -> None:
        day = self._utc_day(now_ms)
        if day != self._day_key:
            self._day_key = day
            self.calls_today = 0
            self.est_cost_usd_today = 0.0
            for pool in self._pool_day_calls:
                self._pool_day_calls[pool] = 0
                self._pool_day_cost[pool] = 0.0

    def _prune_hour_window(self, now_ms: int) -> None:
        cutoff = now_ms - 3_600_000
        while self._call_timestamps_ms and self._call_timestamps_ms[0] < cutoff:
            self._call_timestamps_ms.popleft()
        for dq in self._pool_hour.values():
            while dq and dq[0] < cutoff:
                dq.popleft()

    def _pool_limits(self, pool: str) -> tuple[int, int, float]:
        if pool == "background":
            return (
                self.config.background_max_calls_per_hour,
                self.config.background_max_calls_per_day,
                self.config.background_budget_usd,
            )
        return (
            self.config.max_calls_per_hour,
            self.config.max_calls_per_day,
            self.config.daily_budget_usd,
        )

    def can_call_api(
        self,
        symbol: str,
        now_ms: int | None = None,
        pool: str = "entry",
    ) -> tuple[bool, str]:
        """Return (allowed, reason) for one call from ``pool``.

        Each pool is checked only against its OWN counters and limits:
        ``entry`` uses max_calls_per_hour / max_calls_per_day / daily_budget_usd,
        ``background`` uses the background_* limits. ``symbol`` is the cooldown key
        (for entry reviews: symbol:side:layer, so the other leg is never blocked).
        """
        ts = now_ms if now_ms and now_ms > 0 else utc_now_ms()
        self._roll_day_if_needed(ts)
        self._prune_hour_window(ts)
        if pool not in self._pool_hour:
            pool = "entry"
        per_hour, per_day, budget = self._pool_limits(pool)
        label = "" if pool == "entry" else "background_"

        if budget > 0 and self._pool_day_cost[pool] >= budget:
            return False, f"{label}daily_budget_usd(${budget:.2f}) reached"

        if per_day > 0 and self._pool_day_calls[pool] >= per_day:
            return False, f"{label}max_calls_per_day({per_day}) reached"

        if per_hour > 0 and len(self._pool_hour[pool]) >= per_hour:
            return False, f"{label}max_calls_per_hour({per_hour}) reached"

        cd_ms = max(0, self.config.symbol_cooldown_seconds) * 1000
        last_sym_ms = self._last_symbol_call_ms.get(symbol)
        if cd_ms > 0 and last_sym_ms is not None and 0 <= (ts - last_sym_ms) < cd_ms:
            rem_s = int((cd_ms - (ts - last_sym_ms)) / 1000)
            return False, f"symbol_cooldown({rem_s}s left)"

        return True, "ok"

    def record_call(
        self,
        model: str,
        symbol: str,
        prompt_chars: int = 1600,
        response_chars: int = 400,
        now_ms: int | None = None,
        pool: str = "entry",
    ) -> float:
        ts = now_ms if now_ms and now_ms > 0 else utc_now_ms()
        self._roll_day_if_needed(ts)
        self._prune_hour_window(ts)

        in_tok = max(1, prompt_chars // 4)
        out_tok = max(1, response_chars // 4)
        cost = estimate_call_cost_usd(model, in_tok, out_tok)

        self.calls_total += 1
        self.calls_today += 1
        self._call_timestamps_ms.append(ts)
        if pool not in self._pool_hour:
            pool = "entry"
        self._pool_hour[pool].append(ts)
        self._pool_day_calls[pool] += 1
        self._pool_day_cost[pool] += cost
        if symbol:
            self._last_symbol_call_ms[symbol] = ts

        self.est_input_tokens += in_tok
        self.est_output_tokens += out_tok
        self.est_cost_usd_today += cost
        self.est_cost_usd_total += cost
        return cost

    def record_saved(self, kind: str, model: str) -> float:
        saved = estimate_call_cost_usd(model, _AVG_CALL_INPUT_TOKENS, _AVG_CALL_OUTPUT_TOKENS)
        self.est_saved_usd += saved
        if kind == "cache":
            self.cache_hits += 1
        elif kind == "local_veto":
            self.local_veto_skips += 1
        elif kind == "budget":
            self.budget_skips += 1
        return saved

    def summary(self, now_ms: int | None = None) -> dict[str, Any]:
        ts = now_ms if now_ms and now_ms > 0 else (self._last_symbol_call_ms.get("", 0) or utc_now_ms())

        elapsed_hours = max(1.0 / 60.0, abs(ts - self.started_at_ms) / 3_600_000.0)
        calls_per_hour = self.calls_total / elapsed_hours
        avg_cost_per_call = (
            self.est_cost_usd_total / self.calls_total
            if self.calls_total > 0
            else estimate_call_cost_usd(self.config.model, _AVG_CALL_INPUT_TOKENS, _AVG_CALL_OUTPUT_TOKENS)
        )
        projected_daily_usd = max(self.est_cost_usd_today, calls_per_hour * 24.0 * avg_cost_per_call)
        if self.config.daily_budget_usd > 0:
            projected_daily_usd = min(projected_daily_usd, self.config.daily_budget_usd)
        projected_monthly_usd = projected_daily_usd * 30.0
        krw = self.config.krw_per_usd

        return {
            "provider": self.config.provider,
            "model": self.config.model,
            "day_utc": self._day_key,
            "calls_total": self.calls_total,
            "calls_today": self.calls_today,
            "calls_this_hour": len(self._call_timestamps_ms),
            "entry_calls_today": self._pool_day_calls["entry"],
            "entry_calls_this_hour": len(self._pool_hour["entry"]),
            "background_calls_today": self._pool_day_calls["background"],
            "background_calls_this_hour": len(self._pool_hour["background"]),
            "max_calls_per_hour": self.config.max_calls_per_hour,
            "max_calls_per_day": self.config.max_calls_per_day,
            "daily_budget_usd": self.config.daily_budget_usd,
            "cache_hits": self.cache_hits,
            "local_veto_skips": self.local_veto_skips,
            "budget_skips": self.budget_skips,
            "est_input_tokens": self.est_input_tokens,
            "est_output_tokens": self.est_output_tokens,
            "est_cost_usd_today": round(self.est_cost_usd_today, 6),
            "est_cost_krw_today": round(self.est_cost_usd_today * krw, 1),
            "est_cost_usd_total": round(self.est_cost_usd_total, 6),
            "est_saved_usd": round(self.est_saved_usd, 6),
            "projected_monthly_usd": round(projected_monthly_usd, 4),
            "projected_monthly_krw": round(projected_monthly_usd * krw, 0),
        }

    def save_report(self, recent_tickets: list[DeskTicket] | None = None) -> None:
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        data = self.summary()
        if recent_tickets is not None:
            data["recent_tickets"] = [t.model_dump(mode="json") for t in recent_tickets[-20:]]
        self.report_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class TradingDesk:
    """Multi-seat pre-LLM filter + ticket ledger + API cost guard."""

    def __init__(
        self,
        config: AIGateConfig,
        ledger_path: str | Path = "logs/desk_ledger.jsonl",
        report_path: str | Path = "logs/ai_cost_report.json",
    ) -> None:
        self.config = config
        self.ledger_path = Path(ledger_path)
        self.cost_tracker = APICostTracker(config, report_path=report_path)
        self.recent_tickets: deque[DeskTicket] = deque(maxlen=40)

    def evaluate_seats(
        self,
        intent: OrderIntent,
        context: MarketContext,
    ) -> tuple[float, float, float, bool, str]:
        """Run local SIGNAL, WHALE, and RISK seats with 0 LLM calls.

        Returns ``(signal_score, whale_score, desk_score, risk_veto, reason)``.
        """
        signal_score = 0.65
        whale_score = 0.65
        reasons: list[str] = []

        # 1. SIGNAL seat: regime + diagonal/box structure
        struct = (context.timeframe_summary or {}).get("structure") or {}
        if struct:
            box_pos = float(struct.get("box_pos", 0.5))
            sup_broken = bool(struct.get("sup_broken", False))
            res_broken = bool(struct.get("res_broken", False))
            if intent.side == Side.LONG:
                if sup_broken:
                    signal_score -= 0.25
                    reasons.append("지지빗각 이탈")
                if box_pos > 0.80:
                    signal_score -= 0.15
                    reasons.append("박스 상단 과열")
                elif box_pos < 0.35:
                    signal_score += 0.15
                    reasons.append("박스 하단 지지")
            else:
                if res_broken:
                    signal_score -= 0.25
                    reasons.append("저항빗각 돌파")
                if box_pos < 0.20:
                    signal_score -= 0.15
                    reasons.append("박스 하단 추격숏")
                elif box_pos > 0.65:
                    signal_score += 0.15
                    reasons.append("박스 상단 저항")

        if context.regime_1h == MarketRegime.UPTREND and intent.side == Side.SHORT and intent.target_layer >= 3:
            signal_score -= 0.12
            reasons.append("상승장 역추세")
        elif context.regime_1h == MarketRegime.DOWNTREND and intent.side == Side.LONG and intent.target_layer >= 3:
            signal_score -= 0.12
            reasons.append("하락장 역추세")

        # 2. WHALE / DERIV seat: funding rate & news
        deriv = context.derivatives_data or {}
        funding = float(deriv.get("funding_rate", 0.0) or 0.0)
        if intent.side == Side.LONG and funding > 0.001:
            whale_score -= 0.25
            reasons.append(f"롱 펀딩비 과열({funding:.4f})")
        elif intent.side == Side.SHORT and funding < -0.001:
            whale_score -= 0.25
            reasons.append(f"숏 펀딩비 과열({funding:.4f})")

        signal_score = max(0.0, min(1.0, signal_score))
        whale_score = max(0.0, min(1.0, whale_score))
        desk_score = round(signal_score * 0.55 + whale_score * 0.45, 3)

        # 3. RISK seat: hard veto before spending any LLM tokens
        risk_veto = False
        if context.regime_1h == MarketRegime.EXTREME_RISK:
            risk_veto = True
            reasons.append("RISK VETO: EXTREME_RISK")
        elif self.config.desk_enabled and desk_score < self.config.gate_min_score:
            risk_veto = True
            reasons.append(f"GATE({desk_score:.2f} < {self.config.gate_min_score:.2f})")

        reason_str = " · ".join(reasons) if reasons else "데스크 기준 통과"
        return round(signal_score, 3), round(whale_score, 3), desk_score, risk_veto, reason_str

    def record_ticket(
        self,
        intent: OrderIntent,
        context: MarketContext,
        signal_score: float,
        whale_score: float,
        desk_score: float,
        risk_veto: bool,
        outcome: str,
        llm_called: bool,
        est_cost_usd: float,
        reason: str,
    ) -> DeskTicket:
        ts = context.timestamp_ms if context.timestamp_ms > 0 else utc_now_ms()
        ticket = DeskTicket(
            ticket_id=uuid.uuid4().hex[:10],
            timestamp_ms=ts,
            symbol=intent.symbol,
            side=intent.side,
            layer=intent.target_layer,
            signal_score=signal_score,
            whale_score=whale_score,
            desk_score=desk_score,
            risk_veto=risk_veto,
            outcome=outcome,
            llm_called=llm_called,
            est_cost_usd=round(est_cost_usd, 6),
            reason=reason,
        )
        self.recent_tickets.append(ticket)
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(ticket.model_dump_json() + "\n")
            self.cost_tracker.save_report(list(self.recent_tickets))
        except Exception:
            pass
        return ticket

    def snapshot(self) -> dict[str, Any]:
        return {
            "cost": self.cost_tracker.summary(),
            "recent_tickets": [t.model_dump(mode="json") for t in list(self.recent_tickets)[-12:]],
        }


def format_cost_report(report_path: str | Path = "logs/ai_cost_report.json") -> str:
    path = Path(report_path)
    if not path.exists():
        return (
            "[AI 비용 리포트] 아직 기록된 AI 호출 내역이 없습니다.\n"
            f"경로: {path} (봇 실행 후 AI 게이트가 동작하면 자동 생성됩니다.)"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        "=== Moneymaker AI Trading Desk & API 비용 리포트 ===",
        f"모델: {data.get('provider')} / {data.get('model')} (UTC {data.get('day_utc')})",
        f"오늘 호출: {data.get('calls_today')}회 / 한도 {data.get('max_calls_per_day')}회 (시간당 {data.get('calls_this_hour')}/{data.get('max_calls_per_hour')})",
        f"절약된 호출: 캐시 {data.get('cache_hits')}회 · 로컬 RISK/GATE 차단 {data.get('local_veto_skips')}회 · 예산제한 차단 {data.get('budget_skips')}회",
        f"누적 토큰: 입력 {data.get('est_input_tokens', 0):,} / 출력 {data.get('est_output_tokens', 0):,}",
        f"오늘 예상 비용: ${data.get('est_cost_usd_today', 0):.5f} (약 {data.get('est_cost_krw_today', 0):,.1f}원) / 일일 상한 ${data.get('daily_budget_usd', 0):.2f}",
        f"절약된 예상 비용: ${data.get('est_saved_usd', 0):.5f}",
        f"월간 예상 비용(30일 기준): ${data.get('projected_monthly_usd', 0):.4f} (약 {data.get('projected_monthly_krw', 0):,.0f}원)",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Moneymaker AI Trading Desk & Cost Report")
    parser.add_argument("--report", action="store_true", help="Print AI API cost report")
    parser.add_argument("--path", type=str, default="logs/ai_cost_report.json")
    args = parser.parse_args()
    print(format_cost_report(args.path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
