# Stepping-Stone Roadmap to Direct Market Access (DMA) & Colocation

Saved context for future Antigravity sessions on this host.

## Core Architecture Already Built & Verified (`schwab-quant-bot`)
- **Fast `O(1)` Deterministic Engine (Python + 1:1 Rust Twin):** `src/schwab_bot/engine/strategy_core.py` and `rust/schwab_core/` (integer sub-penny ticks `10,000 ticks/$`, microsecond decision latency, `150` Python tests + `7` Rust conformance tests passing).
- **Track A Baseline (Schwab `$0` Commission, 19-Year Proven):** Multi-Asset 9-ETF Daily-Close Swing (`etf_dual_momentum` + `etf_ibs_reversion` + `SGOV` 4.5% Treasury cash sweep + `RegimeGate` `AUTO`/`MANUAL`, `bot etf-swing` CLI + Dashboard Operations panel). Verified `+9.27%` to `+11.33%/yr` CAGR, `18%–24%` max drawdown, `+3.6%` during 2008 GFC (`p = 0.016`).

## The 3 Stepping-Stone Venues to Build Capital & Audited Track Record Toward DMA
1. **Kalshi (US CFTC-Regulated Prediction Market Exchange — Track B #1 Priority for Millisecond Rust Lab):**
   - Direct WebSocket L2 order book (`10–30 ms`), `$0.0001` tick grid (1:1 with `rust/schwab_core`), USD funded, zero `T+1`, zero `$25k` PDT rule.
   - Strategies: Passive Market Making (`0c` maker fee, capturing `2c–5c` spreads with `< 20 ms` cancel-on-news), Black-Scholes fair-value quoting on daily S&P/Nasdaq/BTC/Fed brackets, and exhaustive cross-bracket sum-to-`$1.00` arbitrage.
   - Realistic return range (small-account capacity `$1k–$25k`): `+20% to +60%/yr` if passive adverse selection is controlled (risk: `-15%` to `0%` if news snipers pick off stale quotes).
2. **CME Micro Futures (`MES` Micro S&P / `MNQ` Micro Nasdaq via Tradovate / Interactive Brokers):**
   - Direct futures order book, 23h/day, 1-tick liquidity, works at `$500–$2,000`, zero `$25k` PDT rule, scales from `$2k` to `$500k+`.
   - Realistic return range: `+15% to +35%/yr` with strict risk caps (leverage risk if unguarded).
3. **Interactive Brokers (`IBKR` — US & International Equities + Multi-Asset Swing, `20–60 ms` Direct Routing):**
   - Works at `$2,000+`, direct exchange routing (`IEX`, `NASDAQ`, `NYSE`, international exchanges), 10x faster than Schwab REST, bridge to Sponsored DMA (`FIX`).
   - Realistic return range: `+10% to +25%/yr` steady compounding with lower drawdown (`18%–24%`).

## DMA Capital & Overhead Thresholds
- **Tier 1 — Sponsored DMA / FIX (non-colocated, ~1–5 ms):** Requires `$35k–$50k+` equity (clears `$25k` PDT with buffer + covers `$3k–$6k/yr` platform/data fees).
- **Tier 2 — Colocated Equinix NY4 (`< 1 ms`):** Requires `$150k–$250k+` equity (covers `$25k–$50k/yr` hosting/feed/cross-connect overhead) OR an audited 12-month live Sharpe track record to attract prop-firm / investor capital.
