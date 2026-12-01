# Schwab Quant Trading Bot (`schwab-quant-bot`)

Three-stage long-only US equities (`< $8.00`) strategy lab, real-time L1 paper trader, and Charles Schwab live execution bot built on a `NautilusTrader` Rust-core architecture with deterministic plain-English trade explanations, rolling 1-week gross-to-net evaluation, and dual account-mode protection (`T+1` Cash vs. `$25k+` `1.0x` High-Turnover).

## Architecture & Stages

1. **Stage 1 — Backtest & Rolling 1-Week Strategy Lab (`src/schwab_bot/lab/`, `strategies/`, `data/`)**
   - Automated `< $8.00` daily scanner + editable watchlist (`Polygon.io` + offline synthetic fixtures).
   - 4 isolated `NautilusTrader` long-only strategies (`vwap_pullback`, `orb_breakout`, `rsi_bb_reversion`, `micro_momentum`) with zero broker/HTTP imports.
   - `VectorBT` rolling 1-week walk-forward sweeper (`1.0x` + `2.0x` spread stress) and `NautilusTrader` `BacktestEngine` parity verifier.
2. **Stage 2 — Live L1 Bid/Ask Paper Trader (`src/schwab_bot/adapters/paper_adapter.py`)**
   - Strict `Ask <= limit_price` / `Bid >= limit_price` limit fills behind `DmaAdapterProtocol`, with a 5-day net-positive graduation gate.
3. **Stage 3 — Guarded Charles Schwab Live Adapter (`src/schwab_bot/adapters/schwab_adapter.py`)**
   - `100 req/min` token-bucket pacing, partial-fill-safe `STOP_LIMIT` disaster stops, bounded downward repriced limit exits (zero `MARKET` orders), OAuth2 token expiry tracking, and durable kill switch.
4. **CLI & Local Explainer Dashboard (`src/schwab_bot/cli.py`, `src/schwab_bot/ui/`)**
   - Unified CLI (`scan`, `sweep`, `verify`, `paper`, `live`, `kill`, `ui`) and 5-tab local Streamlit + Plotly dashboard.

## Quickstart

```bash
# Run full test suite (all 9 modules)
.venv/bin/pytest tests -v

# Offline strategy sweep (synthetic data, no API keys needed)
.venv/bin/python -m schwab_bot.cli sweep --strategy vwap_pullback --symbol XYZ --source synthetic --weeks 4

# Launch the 5-tab local Streamlit + Plotly explainer dashboard
.venv/bin/python -m schwab_bot.cli ui
```

Copy `.env.example` to `.env` before connecting Polygon, Databento, or Charles Schwab credentials. Live execution stays disabled by default unless `--stage live`, `LIVE_TRADING_CONFIRMED=true`, and the Stage 2 paper graduation gate all pass.

## Safety Invariants

- **Long-only `< $8.00` equities**, limit orders only (zero `MARKET` orders, zero shorting).
- **Exact Schwab commissions:** `$0.00` on US national exchanges (`NASDAQ`, `NYSE`, `ARCA`, `AMEX`, `IEX`, `BATS`, `TXSE`); `$6.95`/side (`$13.90` round trip) on `OTC` and unverified venues.
- **Dual account modes:**
  - `OPTION_A_CASH_T1`: SQLite `T+1` settled-cash ledger respecting NYSE holidays (zero Good Faith Violations).
  - `OPTION_B_HIGH_TURNOVER_1X`: Unlocks at `>= $25,500` verified equity, hard PDT floor `$25,000`, `max_leverage = 1.0x`.
- **Risk controls:** Pre-trade Spread & Cost Expectancy Gate, per-symbol lock, RTH `09:30–16:00 ET` gate, `15:55 ET` EOD flat exit, `-2.0%` daily max loss circuit breaker, and durable kill switch.

## Docs

- [Design Specification](docs/specs/2026-12-01-schwab-quant-trading-bot-design.md)
- [Implementation Plan](docs/plans/2026-12-01-schwab-quant-trading-bot.md)
