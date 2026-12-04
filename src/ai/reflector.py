"""Self-Reflective Verbal Feedback Agent (arXiv:2510.08068 inspired).

Analyzes recent realized trades, GrokDesk tickets, and ShadowLogger counterfactuals
to produce actionable verbal critiques, a dynamic risk multiplier, and prompt
injections persisted to logs/ai_reflection.json.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from src.models import utc_now_ms

logger = logging.getLogger(__name__)


class ReflectionReport(BaseModel):
    """Structured output of the Reflect agent's periodic trade & shadow critique."""

    updated_at_ms: int
    trades_analyzed: int = 0
    win_rate_pct: float = 0.0
    profit_factor: float = 1.0
    net_pnl_usd: float = 0.0
    shadow_events_analyzed: int = 0
    shadow_veto_accuracy_pct: float = 0.0
    shadow_avoided_pnl_usd: float = 0.0
    risk_multiplier: float = 1.0
    recommended_bias: str = "BALANCED"  # DEFENSIVE | BALANCED | OPPORTUNISTIC
    verbal_critiques: list[str] = Field(default_factory=list)
    prompt_injection: str = ""
    provider: str = "local-reflect"


def load_reflection(root: Path) -> ReflectionReport | None:
    path = root / "logs" / "ai_reflection.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return ReflectionReport.model_validate(data)
    except Exception:
        return None


def save_reflection(root: Path, report: ReflectionReport) -> Path:
    path = root / "logs" / "ai_reflection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path


def _load_shadow_events(root: Path) -> list[dict[str, Any]]:
    path = root / "logs" / "ai_shadow.jsonl"
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                continue
    except Exception:
        return []
    return events


class ReflectAgent:
    """Periodic performance reflection agent that tunes risk & verbal prompts."""

    def reflect(
        self,
        root: Path,
        bot_state: dict[str, Any] | None = None,
        use_llm: bool = True,
    ) -> ReflectionReport:
        state = bot_state or {}
        raw_trades = state.get("trades") or state.get("recent_trades") or []
        closing = [
            t
            for t in raw_trades
            if isinstance(t, dict)
            and (t.get("pnl") is not None or str(t.get("action", "")).startswith("CLOSE"))
        ]

        wins = [float(t.get("pnl") or 0.0) for t in closing if float(t.get("pnl") or 0.0) > 0]
        losses = [abs(float(t.get("pnl") or 0.0)) for t in closing if float(t.get("pnl") or 0.0) < 0]
        trades_analyzed = len(closing)
        win_rate_pct = (len(wins) / trades_analyzed * 100.0) if trades_analyzed > 0 else 0.0
        gross_win = sum(wins)
        gross_loss = sum(losses)
        profit_factor = (
            (gross_win / gross_loss) if gross_loss > 1e-9 else (2.0 if gross_win > 0 else 1.0)
        )
        net_pnl_usd = gross_win - gross_loss

        shadow_events = [e for e in _load_shadow_events(root) if e.get("evaluated")]
        shadow_n = len(shadow_events)
        good_vetos = sum(1 for e in shadow_events if float(e.get("avoided_pnl") or 0.0) > 0)
        shadow_acc = (good_vetos / shadow_n * 100.0) if shadow_n > 0 else 0.0
        shadow_avoided = sum(float(e.get("avoided_pnl") or 0.0) for e in shadow_events)

        # Compute adaptive risk_multiplier (0.50 ~ 1.25)
        risk_mult = 1.0
        bias = "BALANCED"
        critiques: list[str] = []

        if trades_analyzed >= 3:
            if win_rate_pct < 40.0 or profit_factor < 0.9:
                risk_mult = 0.70
                bias = "DEFENSIVE"
                critiques.append(
                    f"최근 승률 {win_rate_pct:.1f}% / 손익비(PF) {profit_factor:.2f}로 저조합니다. L3+ 물타기 비중을 0.7x로 축소하고 추세 확인 후 진입하세요."
                )
            elif win_rate_pct >= 60.0 and profit_factor >= 1.4:
                risk_mult = 1.15
                bias = "OPPORTUNISTIC"
                critiques.append(
                    f"최근 승률 {win_rate_pct:.1f}% / PF {profit_factor:.2f}로 양호합니다. 추세 순방향 L1~L2 비중을 1.15x까지 허용합니다."
                )
            else:
                critiques.append(
                    f"최근 승률 {win_rate_pct:.1f}% / PF {profit_factor:.2f}로 중립 구간입니다. 박스권 상·하단 이탈 여부에 따라 보수적으로 대응하세요."
                )
        else:
            critiques.append(
                "누적 청산 체결이 아직 적어(3건 미만) 기본 리스크 배수(1.00x)를 유지합니다."
            )

        if shadow_n > 0:
            if shadow_acc >= 55.0:
                critiques.append(
                    f"AI 거부(Veto) 적중률 {shadow_acc:.1f}% (방어 손익 ${shadow_avoided:+.2f}): 현재 AI 게이트 필터가 손실 방어에 효과적입니다."
                )
            else:
                critiques.append(
                    f"AI 거부(Veto) 적중률 {shadow_acc:.1f}% (방어 손익 ${shadow_avoided:+.2f}): 과도한 진입 차단을 줄이기 위해 L4 미만 심사는 완화하는 것이 좋습니다."
                )

        # Check recent desk tickets for high-layer stress
        tickets = (state.get("ai_desk") or {}).get("recent_tickets") or []
        high_layer_tickets = [t for t in tickets if int(t.get("layer") or 0) >= 4]
        if len(high_layer_tickets) >= 2:
            risk_mult = max(0.55, round(risk_mult * 0.85, 2))
            bias = "DEFENSIVE"
            critiques.append(
                f"최근 L4+ 고단수 심사 티켓이 {len(high_layer_tickets)}건 발생했습니다. 역추세 추가 물타기보다 부분 익절/헷지 방어를 우선하세요."
            )

        provider = "local-reflect"
        if use_llm:
            llm_critique, used_provider = self._optional_llm_critique(
                trades_analyzed=trades_analyzed,
                win_rate_pct=win_rate_pct,
                profit_factor=profit_factor,
                net_pnl_usd=net_pnl_usd,
                shadow_n=shadow_n,
                shadow_acc=shadow_acc,
                shadow_avoided=shadow_avoided,
                base_critiques=critiques,
            )
            if llm_critique:
                critiques.insert(0, llm_critique)
                provider = used_provider

        prompt_injection = (
            f"[Reflect 에이전트 매매 복기 요약 | 편향: {bias} | 권장 리스크 배수: {risk_mult:.2f}x]\n"
            + "\n".join(f"- {c}" for c in critiques)
        )

        report = ReflectionReport(
            updated_at_ms=utc_now_ms(),
            trades_analyzed=trades_analyzed,
            win_rate_pct=round(win_rate_pct, 2),
            profit_factor=round(profit_factor, 2),
            net_pnl_usd=round(net_pnl_usd, 4),
            shadow_events_analyzed=shadow_n,
            shadow_veto_accuracy_pct=round(shadow_acc, 2),
            shadow_avoided_pnl_usd=round(shadow_avoided, 4),
            risk_multiplier=round(risk_mult, 2),
            recommended_bias=bias,
            verbal_critiques=critiques,
            prompt_injection=prompt_injection,
            provider=provider,
        )
        save_reflection(root, report)
        return report

    def _optional_llm_critique(
        self,
        *,
        trades_analyzed: int,
        win_rate_pct: float,
        profit_factor: float,
        net_pnl_usd: float,
        shadow_n: int,
        shadow_acc: float,
        shadow_avoided: float,
        base_critiques: list[str],
    ) -> tuple[str | None, str]:
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not gemini_key and not openai_key:
            return None, "local-reflect"

        prompt = (
            "다음 봇 매매 성과와 AI Veto 복기 수치를 보고, 다음 매매 세션에 바로 적용할 핵심 교훈 1~2문장을 한국어로 작성하세요.\n"
            f"- 청산 거래: {trades_analyzed}건, 승률: {win_rate_pct:.1f}%, PF: {profit_factor:.2f}, 순손익: ${net_pnl_usd:+.2f}\n"
            f"- AI Veto 평가: {shadow_n}건, 적중률: {shadow_acc:.1f}%, 방어손익: ${shadow_avoided:+.2f}\n"
            f"- 기본 진단: {' / '.join(base_critiques)}"
        )

        if gemini_key:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}"
                resp = httpx.post(
                    url,
                    json={
                        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 180},
                    },
                    timeout=10.0,
                )
                resp.raise_for_status()
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                if text:
                    return text, "gemini-2.5-flash"
            except Exception as exc:
                logger.warning("Reflect Gemini critique failed: %s", exc)

        if openai_key:
            try:
                resp = httpx.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.2,
                        "max_tokens": 180,
                    },
                    timeout=10.0,
                )
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"].strip()
                if text:
                    return text, "openai-gpt-4o-mini"
            except Exception as exc:
                logger.warning("Reflect OpenAI critique failed: %s", exc)

        return None, "local-reflect"
