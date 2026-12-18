# NDX Forecast Engine v0.4 Web

개인 연구용 금융 분석 터미널. Public repository / no API keys or personal trading records.

## Workspaces
- Market monitor: NDX, NQ, QQQ, SOX, VXN; 1m/5m/15m/30m/60m/4h/1d/1wk/1mo; 60-second polling while connected. Yahoo is not a guaranteed real-time feed. 4h aggregated within calendar dates. Current bars can be incomplete.
- Forecast research: completed daily bars, weekly/monthly causal features, historical analogs, editable future OHLC, moving averages, leverage scenarios, historical replay and holdout ML research.
- Optional price-based market context: VXN, SOX, TNX, QQQ and volume, DXY, copper. Lagged one trading session. FRED economic snapshot is separate, not historical vintage data or a forecast input.
- VXN OHLC cross-check Yahoo/CBOE and FRED close. External endpoint availability is not guaranteed.
- Prediction JSON, OHLC and backtest CSV exports. No persistent user data or trading integration.

- Market regime & support research: completed weekly 20/50/100/200 SMA, transparent price-only regime classification, historical tests from above against prior-week known SMA, non-overlapping outcome windows, baseline and Wilson interval, CSV export. Latest-only FRED spreads/rates and Yahoo AI/semiconductor price monitoring are separate; individual corporate CDS and private-company financials are not connected.

## Deploy
Streamlit Community Cloud: repository foobe1225/ndx-forecast-engine, main branch, app.py. Python 3.12 recommended.
Local: pip install -r requirements.txt; streamlit run app.py.
Tests: python -m unittest -v test_engine test_regime.
Historical sample frequencies and uncalibrated classifier outputs are exploratory, not guaranteed probabilities. No exchange-grade streaming feed, tick history, persistent database, or auto trading. NDX volume is not directly traded; use QQQ/NQ separately. Free data may be delayed or unavailable. Data providers' usage terms and licensing apply; do not redistribute without permission.
