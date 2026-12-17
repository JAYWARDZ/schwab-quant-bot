# schwab-quant-bot — Agent Instructions

## Project Mission Gate (Mandatory Subset Rule)
- **Target**: Develop a profitable trading algorithm bot that safely deploys to gather and accumulate wealth on regulated financial markets for the owner.
- **Reason**: The accumulated capital is generated to save the requirements needed to access Direct Market Access (DMA) under brokerage terms and implement further algorithmic trading to accrue further wealth.
- **Mandatory Check**: Every transaction, decision, architecture change, deletion, feature proposal, or strategy evaluation MUST be compared against this Target and Reason before proposing or executing it. Reject or deprioritize work that does not safely move the project closer to profitable wealth accumulation toward DMA.
- **Asset-Class Discipline**: Stay strictly within proven, regulated traditional financial markets (equities, ETFs, options, CME futures, and traditional financial/macro contracts). Do not default to sports betting or crypto markets.
- **Lifetime Institutional Charter**: Long-run regulatory status, alternative venues (ATS/dark pools, DMA, pre-IPO secondaries, CME seat leasing, T-bill margin collateral, prime brokerage), and capital-rung ETAs live in `docs/INSTITUTIONAL_CHARTER.md` (`schwab-quant-bot` supports that broader compounding & institutional-access trajectory).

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

## New-Chat Sync Rule (Windows ↔ linux-vm)
- Upon opening a new chat in this project from Windows (`C:\Workspaces\schwab-quant-bot`), run a single read-only SSH check against `linux-vm` (`~/schwab-quant-bot`) for `git status -sb`, recent commits (`git log -n 10 --oneline`), ahead/behind vs `origin/main`, and recent test/artifact outputs before answering status questions or editing files.
- Do not browse transcripts in other `~/.gemini/antigravity/brain/` directories unless explicitly requested.
- Treat `linux-vm` and `origin/main` as the Git source of truth (never overwrite newer `linux-vm` work with stale local Windows files); report any commit/sync drift immediately and offer to push from `linux-vm` and sync Windows working files (excluding `.env`, `.venv/`, `rust/schwab_core/target/`, and `data/cache/`).
