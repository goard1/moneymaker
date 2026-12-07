# Legacy reports (구버전 리포트)

`Moneymaker_Strategy_Report_v2.7.pdf` was produced before the December 2026 audit with the legacy backtester:

- every maker entry and take-profit was assumed to fill on a bare touch (now `backtest.fill_model: optimistic`),
- the win rate left out hedge partial-unwind losses,
- ETH/SOL ran on 5m data with a one-bar fill delay,
- the "AI gate" effect was the offline mock reviewer,
- parameters were chosen and scored on the same period (in-sample).

Keep it for history only. Re-measure with the current backtester (`fill_model: conservative`) and `python -m src.backtest.walk_forward` before relying on any number.

이 PDF는 2026년 12월 점검 이전의 낙관적 체결 백테스터로 만든 보고서입니다. 기록용으로만 보관하며, 수치를 믿기 전에 현재 백테스터와 워크포워드 도구로 다시 측정하세요.
