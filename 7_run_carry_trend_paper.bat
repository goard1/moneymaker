@echo off
REM Carry + trend portfolio bot - paper trading, rebalances daily at 00:05 UTC (09:05 KST)
cd /d %~dp0
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python -m src.carry_trend.runner paper --capital 10000 --loop
pause
