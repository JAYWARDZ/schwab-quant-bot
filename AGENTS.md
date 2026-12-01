# schwab-quant-bot — Agent Instructions

## Overview
`schwab-quant-bot` is a standalone three-stage long-only US equities (`< $8.00`) strategy lab, real-time paper trader, and Charles Schwab live execution bot built on `NautilusTrader`, `VectorBT`, `schwab-py`, `Polygon.io`, `Databento`, and a local Streamlit + Plotly explainer dashboard (`src/schwab_bot/`).

## Environment & Testing
- Virtual environment: `.venv` (Python 3.13)
- Run tests: `.venv/bin/pytest tests -v`
- Package layout: `src`-layout under `src/schwab_bot/`
- Design spec & implementation plan: `docs/specs/2026-12-01-schwab-quant-trading-bot-design.md` and `docs/plans/2026-12-01-schwab-quant-trading-bot.md`

## Operational & Safety Constraints
- Default trading stage is `BACKTEST`; never activate live execution (`LIVE_TRADING_CONFIRMED=true`) without explicit human approval and passing the Stage 2 1-week paper graduation gate.
- Strategy modules under `src/schwab_bot/strategies/` must never import broker or HTTP libraries (`schwab`, `polygon`, `httpx`, `requests`).
- Enforce Schwab account/API invariants in `BotConfig`: `max_leverage <= 1.0`, `pdt_unlock_floor >= 25000.0`, `schwab_max_req_per_min <= 120`, exact Schwab commissions (`$0.00` national exchanges including `TXSE`; `$6.95` OTC/unknown), and zero `MARKET` orders.
- Never commit secrets, OAuth tokens, databases, runtime state, or virtual environments (`.env`, `tokens/`, `schwab_token.json`, `*_token.json`, `data/`, `*.db`, `*.jsonl`, `*.parquet`, `.venv/`).
