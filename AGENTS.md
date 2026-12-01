# schwab-quant-bot — Experiment Agent Instructions

## Overview
`schwab-quant-bot` is an isolated prototype (`src/schwab_bot/`) for backtesting, paper trading, and guarded execution on Charles Schwab.

## Environment & Testing
- Virtual environment: `experiments/schwab-quant-bot/.venv` (Python 3.13)
- Run tests: `experiments/schwab-quant-bot/.venv/bin/pytest experiments/schwab-quant-bot/tests -v`
- Package layout: `src`-layout under `experiments/schwab-quant-bot/src/schwab_bot/`

## Operational & Safety Constraints
- Default trading stage is `BACKTEST`; never activate live execution (`LIVE_TRADING_CONFIRMED=true`) without explicit human approval.
- Enforce Schwab account/API invariants in `BotConfig`: `max_leverage <= 1.0`, `pdt_unlock_floor >= 25000.0`, and `schwab_max_req_per_min <= 120`.
- Never commit secrets, tokens, databases, or virtual environments (`.env`, `tokens/`, `*.db`, `*.jsonl`, `*.parquet`, `.venv/`).
